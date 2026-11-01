#!/usr/bin/env python3
"""量一個模型處理輸入（prefill）的速度（issue #100）：一次只送一個請求，輸入長度從 64 到 2000 個 token，
只要 1 個輸出 token，量從送出到拿到回覆的時間。

時間 = 固定開銷 + 輸入長度 / prefill 速度，所以 prefill 速度取「時間對輸入長度」迴歸直線斜率的倒數，
固定開銷（HTTP、排程、取樣）不會算進去。router 的 MODEL_TABLE 用的就是這個速度。
輸入直接給 token 編號（同一個編號重複 N 次），長度精確，不受 tokenizer 影響。

結果追加寫到 <out>/prefill.csv：model, prompt_tokens, run, seconds。run=0 是暖機，不算。

用法：
  python3 experiments/oversub-prep/prefill.py --model Qwen/Qwen2.5-7B-Instruct --name 7B --out "$RESULT_DIR"
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

LENGTHS = (64, 128, 256, 512, 1024, 2000)
TOKEN_ID = 9707  # Qwen2.5 的「Hello」


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_healthy(proc: subprocess.Popen, port: int, timeout: float, log: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"伺服器啟動失敗（結束碼 {proc.returncode}），見 {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{timeout:.0f} 秒內沒啟動完成，見 {log}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--port", type=int, default=20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 10000)
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    log_name = f"server_prefill_{args.name}.log"
    log = open(args.out / log_name, "w")
    # 跟主實驗一樣的最大長度；不開 kvcached，量的是模型本身的速度
    proc = subprocess.Popen(["vllm", "serve", args.model, "--port", str(args.port), "--served-model-name", args.name,
                             "--no-enable-prefix-caching", "--max-model-len", "2048"],
                            env=dict(os.environ, ENABLE_KVCACHED="false"), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    path = args.out / "prefill.csv"
    new = not path.exists()
    try:
        wait_healthy(proc, args.port, args.timeout, log_name)
        url = f"http://127.0.0.1:{args.port}/v1/completions"
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["model", "prompt_tokens", "run", "seconds"])
            for run in range(args.runs + 1):  # 第 0 輪暖機：第一次遇到某個長度會比較慢
                for n in LENGTHS:
                    t = time.perf_counter()
                    reply = post(url, {"model": args.name, "prompt": [TOKEN_ID] * n, "max_tokens": 1}, args.timeout)
                    seconds = time.perf_counter() - t
                    got = reply.get("usage", {}).get("prompt_tokens", n)
                    w.writerow([args.name, got, run, round(seconds, 5)])
                    f.flush()
            print(f"[{time.strftime('%T')}] {args.name} 量完 {args.runs} 輪 × {len(LENGTHS)} 種長度", flush=True)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        log.close()


if __name__ == "__main__":
    main()
