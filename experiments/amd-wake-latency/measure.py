#!/usr/bin/env python3
"""在一張 R9700 上量「從休眠到能回應」和「從零啟動到能回應」（issue #115，對照 #8）。

流程和 experiments/wake-latency/measure.py 相同，記憶體改讀這張 AMD 卡的 VRAM：
  1. 從零啟動一次當暖機（run=0，不算進結果），接著做 N 次「休眠 → 喚醒 → 送一個請求」
  2. 關掉伺服器，再從零啟動 N 次，每次送一個請求就關掉（對照組）

休眠用 vLLM 的 sleep mode level 1：權重搬到主記憶體、KV cache 丟掉；喚醒時權重經 PCIe 搬回 GPU。
「能回應」的定義：送一個只要 1 個 token 的請求，拿到回覆的那一刻。

結果追加寫到 <out>/wake.csv，欄位和 #8 相同，圖才能沿用同一種讀法：
  model, method（wake 或 cold）, run, total_s, ready_s, sleep_s, mem_sleep_mib, mem_mib

用法：
  python3 experiments/amd-wake-latency/measure.py --model Qwen/Qwen2.5-0.5B-Instruct --name 0.5B --out "$RESULT_DIR"
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FIELDS = ["model", "method", "run", "total_s", "ready_s", "sleep_s", "mem_sleep_mib", "mem_mib"]

# 假伺服器：照 vLLM 的路徑回應，每個動作稍微停一下，讓秒數不是 0
FAKE_SERVER = """
import http.server, sys, time
class H(http.server.BaseHTTPRequestHandler):
    def reply(self, code, body=b"{}"):
        self.send_response(code); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self.reply(200 if self.path == "/health" else 404)
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.startswith(("/sleep", "/wake_up", "/v1/completions")):
            time.sleep(0.05); self.reply(200)
        else:
            self.reply(404)
    def log_message(self, *a): pass
time.sleep(0.2)
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


class Server:
    def __init__(self, args, log_name: str):
        self.args = args
        self.url = f"http://127.0.0.1:{args.port}"
        if args.fake:
            cmd = [sys.executable, "-c", FAKE_SERVER, str(args.port)]
        else:
            cmd = ["vllm", "serve", args.model, "--port", str(args.port), "--served-model-name", args.name,
                   "--no-enable-prefix-caching", "--max-model-len", "4096", "--enable-sleep-mode"]
        # VLLM_SERVER_DEV_MODE 打開 /sleep、/wake_up 這兩個管理用的路徑
        env = dict(os.environ, VLLM_SERVER_DEV_MODE="1", ENABLE_KVCACHED="false")
        self.log = open(args.out / log_name, "w")
        self.started = time.perf_counter()
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def wait_healthy(self) -> float:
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
            time.sleep(0.1)
        raise RuntimeError(f"{self.args.timeout:.0f} 秒內沒啟動完成，見 {self.log.name}")

    def post(self, path: str, body: dict | None = None) -> float:
        data = json.dumps(body or {}).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.args.timeout) as r:
            r.read()
        return time.perf_counter() - t

    def ask(self) -> float:
        return self.post("/v1/completions", {"model": self.args.name, "prompt": "Hello", "max_tokens": 1})

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


def gpu_mem_mib(args) -> int | None:
    """整張 R9700 目前用掉的 VRAM，單位 MiB。#18 的 job 1511 顯示 Slurm 的 0 號就是 drm card5。"""
    if args.fake:
        return None
    raw = os.environ.get("ROCR_VISIBLE_DEVICES", "0").split(",")[0].strip()
    try:
        card = 5 + int(raw)
    except ValueError:
        return None
    path = Path(f"/sys/class/drm/card{card}/device/mem_info_vram_used")
    try:
        return int(path.read_text()) // (1024 * 1024)
    except OSError:
        return None


def wait_gpu_free(args, limit_mib: int = 1000) -> None:
    """上一個伺服器的記憶體放乾淨再開下一個，最多等 60 秒。"""
    for _ in range(120):
        mem = gpu_mem_mib(args)
        if mem is None or mem < limit_mib:
            return
        time.sleep(0.5)


def record(args, **row) -> None:
    path = args.out / "wake.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in dict(model=args.name, **row).items()})
    print(f"[{time.strftime('%T')}] {args.name} {row['method']} 第 {row['run']} 次：{row['total_s']:.2f} 秒", flush=True)


def cold_start(args, run: int, keep: bool = False) -> Server:
    wait_gpu_free(args)
    s = Server(args, f"server_{args.name}_cold{run}.log")
    try:
        ready = s.wait_healthy()
        s.ask()
        total = time.perf_counter() - s.started
    except Exception:
        s.stop()
        raise
    record(args, method="cold", run=run, total_s=total, ready_s=ready, mem_mib=gpu_mem_mib(args))
    if not keep:
        s.stop()
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HuggingFace 模型名稱")
    ap.add_argument("--name", required=True, help="寫進結果的簡稱，例如 0.5B")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=5, help="休眠喚醒、從零啟動各做幾次（預設 5）")
    ap.add_argument("--idle", type=float, default=5, help="休眠後等幾秒再喚醒（預設 5）")
    ap.add_argument("--port", type=int, default=20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 10000)
    ap.add_argument("--timeout", type=float, default=900, help="啟動或單一請求最多等幾秒")
    ap.add_argument("--fake", action="store_true", help="用假伺服器測流程")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    s = cold_start(args, run=0, keep=True)  # 暖機：第一次啟動會建編譯快取，比之後慢
    try:
        for run in range(1, args.runs + 1):
            sleep_s = s.post("/sleep?level=1")
            time.sleep(args.idle)
            mem_sleep = gpu_mem_mib(args)
            t = time.perf_counter()
            ready = s.post("/wake_up")
            s.ask()
            total = time.perf_counter() - t
            record(args, method="wake", run=run, total_s=total, ready_s=ready, sleep_s=sleep_s,
                   mem_sleep_mib=mem_sleep, mem_mib=gpu_mem_mib(args))
    finally:
        s.stop()

    for run in range(1, args.runs + 1):
        cold_start(args, run)


if __name__ == "__main__":
    main()
