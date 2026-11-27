#!/usr/bin/env python3
"""照設定檔一次開起多個模型，全部能回應後寫出 endpoints.json，然後守著它們。

任何一個模型啟動失敗、逾時、或中途掛掉，就把全部關掉並以非 0 結束。
收到 SIGTERM／Ctrl-C（例如 sbatch 腳本結束）時也會把全部關掉。

設定檔寫 sleep_after_start: true 時，每個模型就緒後先叫它休眠（權重搬到主記憶體）再開同卡的下一個，
用在權重加起來超過卡的記憶體的超賣實驗。模型要帶 --enable-sleep-mode，並設 VLLM_SERVER_DEV_MODE=1。

模型寫 backup_of: <另一個模型的 name> 時，它是那個模型在另一張卡上的備份（#114 搬卡用）：
用那個 name 對外回應，所以請求不用改名字；endpoints.json 也會帶 backup_of，router 靠它認出備份。

用法（在 sbatch 裡，背景執行，等 endpoints.json 出現再開始實驗）：
  python3 launch/launch.py launch/models.yaml --out-dir "$RESULT_DIR" &
  while [ ! -f "$RESULT_DIR/endpoints.json" ]; do kill -0 $! || exit 1; sleep 2; done

筆電上測流程（用假伺服器代替 vLLM，不需要 GPU）：
  python3 launch/launch.py launch/models.yaml --out-dir /tmp/launch-test --fake
"""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import yaml

MODES = ("kvcached", "fixed")
PORT_RETRIES = 3  # port 被佔用時最多換幾次

# 假伺服器：/health 回 200。模型名稱是 fake/fail 時直接失敗，用來測「一個失敗就全部關掉」
FAKE_SERVER = """
import http.server, sys
if sys.argv[2] == "fake/fail":
    sys.exit("假的啟動失敗")
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404); self.end_headers()
    def do_POST(self):
        self.send_response(200 if self.path.startswith("/sleep") else 404); self.end_headers()
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    mode = cfg.get("mode")
    if mode not in MODES:
        sys.exit(f"mode 要是 {MODES} 之一，現在是 {mode!r}")
    names = [m["name"] for m in cfg["models"]]
    if len(names) != len(set(names)):
        sys.exit("models 裡的 name 不能重複")
    if mode == "fixed":
        per_gpu: dict[int, float] = {}
        for m in cfg["models"]:
            if "gpu_memory_utilization" not in m:
                sys.exit(f"fixed 模式下 {m['name']} 要設 gpu_memory_utilization")
            per_gpu[m["gpu"]] = per_gpu.get(m["gpu"], 0) + m["gpu_memory_utilization"]
        over = {g: round(u, 3) for g, u in per_gpu.items() if u > 1}
        if over:
            sys.exit(f"fixed 模式下同一張卡的 gpu_memory_utilization 加總超過 1：{over}")
    return cfg


def default_base_port() -> int:
    # 依 job 編號錯開，避免同一台機器上的其他 job 撞到（每個 job 最多 100 個 port）
    return 20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 400 * 100


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_command(cfg: dict, m: dict, port: int, fake: bool) -> list[str]:
    if fake:
        return [sys.executable, "-c", FAKE_SERVER, str(port), m["model"]]
    cmd = ["vllm", "serve", m["model"], "--port", str(port), "--served-model-name", m.get("backup_of") or m["name"],
           "--no-enable-prefix-caching", "--max-model-len", str(cfg.get("max_model_len", 4096))]
    if cfg["mode"] == "fixed":
        cmd += ["--gpu-memory-utilization", str(m["gpu_memory_utilization"])]
    return cmd + [str(a) for a in m.get("extra_args", [])]


def build_env(cfg: dict, m: dict) -> dict:
    gpu = str(m["gpu"])
    env = dict(os.environ)
    # AMD 的 vLLM 看 ROCR。只有 AMD 實驗的 sbatch 會設 USE_ROCM=1。
    # HIP_VISIBLE_DEVICES 是「ROCR 留下的卡」裡的第幾張。兩套都設成 1 時，
    # 等於在只剩一張卡之後還要第 2 張，vLLM 會報沒有 GPU（job 1814）。
    # GPU_DEVICE_ORDINAL 是 Slurm 的另一套編號，留著會讓 rocprofiler 直接中止（job 1810）。
    if os.environ.get("USE_ROCM") == "1":
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("GPU_DEVICE_ORDINAL", None)
        env.pop("HIP_VISIBLE_DEVICES", None)
        env["ROCR_VISIBLE_DEVICES"] = gpu
    else:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    if cfg["mode"] == "kvcached":
        # 同一張卡上的模型共用一個 IPC 名稱，kvcached 才會把它們算在同一個記憶體池
        job = os.environ.get("SLURM_JOB_ID", "local")
        env.update(ENABLE_KVCACHED="true", KVCACHED_AUTOPATCH="1", KVCACHED_IPC_NAME=f"kvc_{job}_gpu{m['gpu']}")
    else:
        env["ENABLE_KVCACHED"] = "false"
    return env


def put_to_sleep(port: int, timeout: float) -> bool:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/sleep?level=1", data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status < 300
    except OSError:
        return False


def healthy(port: int) -> bool:
    # port 上可能是別的程式（例如先開的 vLLM 內部連線，#134），回的不是 HTTP，也當成還沒好（#173 補跑時因此整個當掉）
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except (OSError, http.client.HTTPException):
        return False


class Launcher:
    def __init__(self, cfg: dict, out_dir: Path, base_port: int, timeout: float, fake: bool):
        self.cfg, self.out_dir, self.timeout, self.fake = cfg, out_dir, timeout, fake
        self.models = [dict(m, port=base_port + i) for i, m in enumerate(cfg["models"])]
        self.procs: dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()
        self.failed = threading.Event()
        self.error = ""

    def fail(self, msg: str) -> None:
        with self.lock:
            if not self.error:
                self.error = msg
        self.failed.set()

    def start_one(self, m: dict) -> bool:
        path = self.out_dir / f"server_{m['name']}.log"
        log = open(path, "w")
        proc = subprocess.Popen(build_command(self.cfg, m, m["port"], self.fake), env=build_env(self.cfg, m),
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        with self.lock:
            self.procs[m["name"]] = proc
        retries = PORT_RETRIES
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.failed.is_set():
                return False
            if proc.poll() is not None:
                # 預先排好的 port 在 Linux 隨機分配的範圍內，偶爾被先開的 vLLM 內部連線拿走（#134），換一個重開
                if retries and "Address already in use" in path.read_text(encoding="utf-8", errors="replace"):
                    retries -= 1
                    old, m["port"] = m["port"], free_port()
                    print(f"[{time.strftime('%T')}] {m['name']} 的 port {old} 被佔用，改用 {m['port']} 重開", flush=True)
                    log = open(path, "a")
                    proc = subprocess.Popen(build_command(self.cfg, m, m["port"], self.fake),
                                            env=build_env(self.cfg, m), stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                    with self.lock:
                        self.procs[m["name"]] = proc
                    continue
                self.fail(f"{m['name']} 啟動失敗（結束碼 {proc.returncode}），見 server_{m['name']}.log")
                return False
            if healthy(m["port"]):
                print(f"[{time.strftime('%T')}] {m['name']} 就緒：GPU {m['gpu']}，port {m['port']}", flush=True)
                if self.cfg.get("sleep_after_start"):
                    if not put_to_sleep(m["port"], max(10.0, deadline - time.monotonic())):
                        self.fail(f"{m['name']} 就緒後叫它休眠失敗，見 server_{m['name']}.log")
                        return False
                    print(f"[{time.strftime('%T')}] {m['name']} 已休眠", flush=True)
                return True
            time.sleep(0.5 if self.fake else 2)
        self.fail(f"{m['name']} 在 {self.timeout:.0f} 秒內沒啟動完成，見 server_{m['name']}.log")
        return False

    def start_gpu(self, models: list[dict]) -> None:
        # 同一張卡上一個一個開：vLLM 啟動時會量剩餘記憶體，同時開會互相干擾
        for m in models:
            try:
                ok = self.start_one(m)
            except Exception as e:  # 沒接住的錯誤要算失敗，不然這張卡剩下的模型沒開，卻當成全部開好了
                self.fail(f"{m['name']} 啟動時出錯：{e!r}，見 server_{m['name']}.log")
                return
            if not ok:
                return

    def start_all(self) -> bool:
        by_gpu: dict[int, list[dict]] = {}
        for m in self.models:
            by_gpu.setdefault(m["gpu"], []).append(m)
        threads = [threading.Thread(target=self.start_gpu, args=(ms,)) for ms in by_gpu.values()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return not self.failed.is_set()

    def write_endpoints(self) -> None:
        endpoints = [{"name": m["name"], "model": m["model"], "gpu": m["gpu"], "port": m["port"],
                      "url": f"http://127.0.0.1:{m['port']}", "pid": self.procs[m["name"]].pid,
                      "asleep": bool(self.cfg.get("sleep_after_start")),
                      **({"backup_of": m["backup_of"]} if m.get("backup_of") else {})}
                     for m in self.models]
        tmp = self.out_dir / "endpoints.json.tmp"
        tmp.write_text(json.dumps({"mode": self.cfg["mode"], "models": endpoints}, indent=2), encoding="utf-8")
        tmp.replace(self.out_dir / "endpoints.json")  # 一次換上，等待的人不會讀到寫一半的檔案

    def watch(self) -> None:
        while not self.failed.is_set():
            for name, proc in self.procs.items():
                if proc.poll() is not None:
                    self.fail(f"{name} 執行中掛掉（結束碼 {proc.returncode}），見 server_{name}.log")
                    break
            self.failed.wait(2)

    def stop_all(self) -> None:
        for proc in self.procs.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)  # 連同 vLLM 自己開的子程式一起關
                except (ProcessLookupError, AttributeError):
                    proc.terminate()
        deadline = time.monotonic() + 30
        for proc in self.procs.values():
            try:
                proc.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, AttributeError):
                    proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True, help="log 與 endpoints.json 寫到這裡")
    ap.add_argument("--base-port", type=int, default=default_base_port())
    ap.add_argument("--timeout", type=float, default=600, help="每個模型最多等幾秒啟動")
    ap.add_argument("--fake", action="store_true", help="用假伺服器代替 vLLM，筆電上測流程用")
    args = ap.parse_args()

    cfg = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "endpoints.json").unlink(missing_ok=True)
    launcher = Launcher(cfg, args.out_dir, args.base_port, args.timeout, args.fake)

    stopped = []  # 被外部要求關閉（正常結束），不算失敗

    def on_signal(signum, _frame):
        stopped.append(signum)
        launcher.failed.set()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    try:
        if launcher.start_all():
            launcher.write_endpoints()
            print(f"全部 {len(launcher.models)} 個模型就緒（{cfg['mode']} 模式），寫出 {args.out_dir / 'endpoints.json'}",
                  flush=True)
            launcher.watch()
    finally:
        launcher.stop_all()
    if stopped and not launcher.error:
        print(f"收到 {signal.Signals(stopped[0]).name}，已關閉全部模型", flush=True)
        return 0
    print(f"錯誤：{launcher.error or '啟動被中斷'}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
