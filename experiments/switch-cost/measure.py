#!/usr/bin/env python3
"""量一個模型「換到另一張卡」要多久，以及換卡期間送進來的請求要等多久（issue #113）。

搬卡耗時的定義：從決定搬（t0）到新卡上的模型回出第一個字。舊卡上的模型怎麼收不算在內。
搬卡期間每 --interval 秒來一個請求，先排隊，新卡好了才一起送出（模擬 router 在搬卡期間把請求留住），
記錄每個請求從到達到拿到回覆等了多久、有沒有成功。

做法（同一個模型，卡 A 是原本的卡，卡 B 是搬過去的新卡）：
  inplace       對照組：卡 A 上休眠（level 1）→ 原地喚醒，不換卡
  backup        卡 B 上先放一份睡著的備份（level 1：權重搬到主記憶體），搬卡＝叫醒它
  backup_l2     探索：備份用 level 2 休眠（權重整份丟掉，不佔主記憶體），搬卡＝叫醒後重新載入權重
  cold_cached   在卡 B 從頭開模型，權重檔已在主記憶體的檔案快取（page cache）
  cold_eager    同 cold_cached，加 --enforce-eager（跳過啟動時的編譯和 CUDA graph 預錄）
  cold_nocache  同 cold_cached，但先把權重檔趕出檔案快取，逼它從硬碟讀
每種做法做 --runs 次。所有冷啟動共用 vLLM 的編譯快取（第一次啟動時建好）。

結果追加寫到 <out>/switch.csv，一列一次搬卡：
  model, method, run
  total_s       t0 到新卡回出第一個字
  ready_s       inplace/backup：喚醒指令花的時間；backup_l2：喚醒加重新載入；cold_*：t0 到 /health 回 200
  mem_idle_mib  搬卡前卡 B（inplace 是卡 A）用掉的記憶體：備份睡著時的佔用，冷啟動則是空卡
  mem_mib       回覆後同一張卡用掉的記憶體
  host_rss_mib  搬卡前備份程式（含子程式）佔的主記憶體；冷啟動不量
  n_req, n_fail 搬卡期間到達的請求數、失敗數
  wait_mean_s, wait_max_s  這些請求從到達到拿到回覆的平均、最久時間
  note          補充，例如 cold_nocache 趕快取後還剩多少在快取裡、探索做法的錯誤訊息
每個請求另外寫到 <out>/requests.csv（model, method, run, arrive_s, latency_s, ok）。

用法：
  python3 experiments/switch-cost/measure.py --model Qwen/Qwen2.5-0.5B-Instruct --name 0.5B --gpus 0,1 --out "$RESULT_DIR"
筆電上測流程（假伺服器，不需要 GPU）：
  python experiments/switch-cost/measure.py --model fake --name fake --gpus 0,1 --out /tmp/switch-test --runs 2 --fake
"""
import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FIELDS = ["model", "method", "run", "total_s", "ready_s", "mem_idle_mib", "mem_mib", "host_rss_mib",
          "n_req", "n_fail", "wait_mean_s", "wait_max_s", "note"]
REQ_FIELDS = ["model", "method", "run", "arrive_s", "latency_s", "ok"]

# 假伺服器：照 vLLM 的路徑回應，每個動作稍微停一下，讓秒數不是 0
FAKE_SERVER = """
import http.server, socketserver, sys, time
class H(http.server.BaseHTTPRequestHandler):
    def reply(self, code, body=b"{}"):
        self.send_response(code); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self.reply(200 if self.path == "/health" else 404)
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.startswith(("/sleep", "/wake_up", "/collective_rpc", "/v1/completions")):
            time.sleep(0.05); self.reply(200)
        else:
            self.reply(404)
    def log_message(self, *a): pass
class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
time.sleep(0.3)
S(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


class Server:
    def __init__(self, args, gpu: str, port: int, log_name: str, extra: tuple = ()):
        self.args = args
        self.url = f"http://127.0.0.1:{port}"
        if args.fake:
            cmd = [sys.executable, "-c", FAKE_SERVER, str(port)]
        else:
            cmd = ["vllm", "serve", args.model, "--port", str(port), "--served-model-name", args.name,
                   "--no-enable-prefix-caching", "--max-model-len", "4096", "--enable-sleep-mode", *extra]
        # VLLM_SERVER_DEV_MODE 打開 /sleep、/wake_up、/collective_rpc 這些管理用的路徑
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, VLLM_SERVER_DEV_MODE="1", ENABLE_KVCACHED="false")
        self.log = open(args.out / log_name, "w")
        self.started = time.perf_counter()
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def wait_healthy(self) -> float:
        """等到 /health 回 200，回傳從啟動到現在幾秒。"""
        deadline = self.started + self.args.timeout
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"伺服器啟動失敗（結束碼 {self.proc.returncode}），見 {self.log.name}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return time.perf_counter() - self.started
            except OSError:
                pass
            time.sleep(0.05)
        raise RuntimeError(f"{self.args.timeout:.0f} 秒內沒啟動完成，見 {self.log.name}")

    def post(self, path: str, body: dict | None = None) -> float:
        data = json.dumps(body or {}).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.args.timeout) as r:
            r.read()
        return time.perf_counter() - t

    def ask(self, max_tokens: int = 1) -> float:
        return self.post("/v1/completions", {"model": self.args.name, "prompt": "Hello", "max_tokens": max_tokens})

    def host_rss_mib(self) -> int | None:
        """這個伺服器和它的子程式（vLLM 的引擎跑在子程式）佔的主記憶體。"""
        if self.args.fake:
            return None
        import psutil  # vLLM 本身就依賴 psutil
        p = psutil.Process(self.proc.pid)
        procs = [p, *p.children(recursive=True)]
        return round(sum(x.memory_info().rss for x in procs) / 2**20)

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


class Arrivals:
    """t0 起每 interval 秒來一個請求，先排隊；release() 時一起送出，記錄每個請求等了多久。"""

    def __init__(self, interval: float):
        self.interval = interval
        self.t0 = time.perf_counter()
        self.times: list[float] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._arrive, daemon=True)
        self.thread.start()

    def _arrive(self) -> None:
        n = 0
        while not self.done.is_set():
            self.times.append(time.perf_counter())
            n += 1
            self.done.wait(self.t0 + n * self.interval - time.perf_counter())

    def release(self, server: Server) -> list[tuple[float, float, bool]]:
        """新卡好了：停止產生請求，把排隊的請求一起送出。回傳 (到達時刻, 等待秒數, 是否成功)。"""
        self.done.set()
        self.thread.join()

        def send(arrive: float) -> tuple[float, float, bool]:
            try:
                server.ask(max_tokens=16)
                ok = True
            except (OSError, urllib.error.HTTPError):
                ok = False
            return arrive - self.t0, time.perf_counter() - arrive, ok

        with ThreadPoolExecutor(max_workers=64) as pool:
            return list(pool.map(send, self.times))


def gpu_mem_mib(args, gpu: str) -> int | None:
    if args.fake:
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", gpu],
                         capture_output=True, text=True)
    try:
        return int(out.stdout.strip())
    except ValueError:
        return None


def wait_gpu_free(args, gpu: str, limit_mib: int = 1000) -> None:
    """上一個伺服器的記憶體放乾淨再開下一個，最多等 60 秒。"""
    for _ in range(120):
        mem = gpu_mem_mib(args, gpu)
        if mem is None or mem < limit_mib:
            return
        time.sleep(0.5)


def model_files(args) -> list[Path]:
    """這個模型在 HF 快取裡的權重檔（blobs 是實際內容，snapshots 底下只是連結）。"""
    repo = "models--" + args.model.replace("/", "--")
    blobs = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub" / repo / "blobs"
    return sorted(p for p in blobs.iterdir() if p.is_file()) if blobs.is_dir() else []


def evict_page_cache(args) -> str:
    """把模型權重檔趕出檔案快取，不需要 root。回傳趕完後還有多少在快取裡（有 fincore 才量得到）。"""
    if args.fake:
        return "fake"
    files = model_files(args)
    if not files:
        return "找不到權重檔，沒趕快取"
    for p in files:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    if not shutil.which("fincore"):
        return "已趕快取（沒有 fincore，無法確認）"
    out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES,SIZE", *map(str, files)],
                         capture_output=True, text=True)
    res = size = 0
    for line in out.stdout.split("\n"):
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            res, size = res + int(parts[0]), size + int(parts[1])
    return f"趕快取後仍在快取 {res / 2**20:.0f} / {size / 2**20:.0f} MiB"


def record(args, method: str, run: int, total: float, reqs: list, **extra) -> None:
    waits = [w for _, w, _ in reqs]
    row = dict(model=args.name, method=method, run=run, total_s=total, n_req=len(reqs),
               n_fail=sum(not ok for _, _, ok in reqs), wait_mean_s=sum(waits) / len(waits) if waits else None,
               wait_max_s=max(waits, default=None), **extra)
    path = args.out / "switch.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    path = args.out / "requests.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(REQ_FIELDS)
        for arrive, wait, ok in reqs:
            w.writerow([args.name, method, run, round(arrive, 3), round(wait, 3), int(ok)])
    print(f"[{time.strftime('%T')}] {args.name} {method} 第 {run} 次：{total:.2f} 秒，"
          f"期間 {row['n_req']} 個請求、失敗 {row['n_fail']} 個", flush=True)


def wake_runs(args, method: str, s: Server, gpu: str, level: int) -> None:
    """s 已經在 gpu 上啟動。每次：休眠 → t0 → 喚醒（level 2 再重新載入權重）→ 回出第一個字。"""
    for run in range(1, args.runs + 1):
        s.post(f"/sleep?level={level}")
        time.sleep(args.idle)
        mem_idle, rss = gpu_mem_mib(args, gpu), s.host_rss_mib()
        arrivals = Arrivals(args.interval)
        ready = s.post("/wake_up")
        if level == 2:
            ready += s.post("/collective_rpc", {"method": "reload_weights"})
        s.ask()
        total = time.perf_counter() - arrivals.t0
        reqs = arrivals.release(s)
        record(args, method, run, total, reqs, ready_s=ready, mem_idle_mib=mem_idle, mem_mib=gpu_mem_mib(args, gpu),
               host_rss_mib=rss)


def cold_runs(args, method: str, gpu: str, port: int, extra: tuple = (), evict: bool = False) -> None:
    """每次：（趕快取）→ t0 → 在 gpu 上從頭開模型 → 回出第一個字 → 關掉。"""
    for run in range(1, args.runs + 1):
        wait_gpu_free(args, gpu)
        note = evict_page_cache(args) if evict else ""
        mem_idle = gpu_mem_mib(args, gpu)
        arrivals = Arrivals(args.interval)
        s = Server(args, gpu, port, f"server_{args.name}_{method}{run}.log", extra)
        s.started = arrivals.t0
        try:
            ready = s.wait_healthy()
            s.ask()
            total = time.perf_counter() - arrivals.t0
            reqs = arrivals.release(s)
            record(args, method, run, total, reqs, ready_s=ready, mem_idle_mib=mem_idle,
                   mem_mib=gpu_mem_mib(args, gpu), note=note)
        finally:
            s.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HuggingFace 模型名稱")
    ap.add_argument("--name", required=True, help="寫進結果的簡稱，例如 0.5B")
    ap.add_argument("--gpus", required=True, help="原本的卡,新卡，例如 Slurm 分到的 CUDA_VISIBLE_DEVICES")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=5, help="每種做法做幾次（預設 5）")
    ap.add_argument("--idle", type=float, default=5, help="休眠後等幾秒再喚醒（預設 5）")
    ap.add_argument("--interval", type=float, default=0.2, help="搬卡期間每幾秒來一個請求（預設 0.2）")
    ap.add_argument("--port", type=int, default=20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 10000 * 2)
    ap.add_argument("--timeout", type=float, default=900, help="啟動或單一請求最多等幾秒")
    ap.add_argument("--fake", action="store_true", help="用假伺服器測流程")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gpu_a, gpu_b = args.gpus.split(",")[:2]
    port_a, port_b = args.port, args.port + 1

    # 1. 對照組：卡 A 上原地喚醒。第一次啟動會建編譯快取、把權重讀進檔案快取，不算進結果
    s = Server(args, gpu_a, port_a, f"server_{args.name}_warmup.log")
    try:
        s.wait_healthy()
        s.ask()
        wake_runs(args, "inplace", s, gpu_a, level=1)
    finally:
        s.stop()

    # 2. 卡 B 上睡著的備份（level 1）
    s = Server(args, gpu_b, port_b, f"server_{args.name}_backup.log")
    try:
        s.wait_healthy()
        s.ask()
        wake_runs(args, "backup", s, gpu_b, level=1)
    finally:
        s.stop()

    # 3. 在卡 B 從頭開模型。nocache 放最後，免得趕掉快取影響其他兩種
    cold_runs(args, "cold_cached", gpu_b, port_b)
    cold_runs(args, "cold_eager", gpu_b, port_b, extra=("--enforce-eager",))
    cold_runs(args, "cold_nocache", gpu_b, port_b, evict=True)

    # 4. 探索：level 2 的備份。vLLM 這條路比較少人用，失敗只記下來，不影響前面的結果
    wait_gpu_free(args, gpu_b)
    s = Server(args, gpu_b, port_b, f"server_{args.name}_backup_l2.log")
    try:
        s.wait_healthy()
        s.ask()
        wake_runs(args, "backup_l2", s, gpu_b, level=2)
    except Exception as e:  # noqa: BLE001
        record(args, "backup_l2", 0, 0.0, [], note=f"失敗：{e}"[:200])
    finally:
        s.stop()


if __name__ == "__main__":
    main()
