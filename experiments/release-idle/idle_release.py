#!/usr/bin/env python3
"""閒置自動還記憶體的監看程式（第 2 階段的「輕量解法」）。

每秒讀一次 vLLM 的 /metrics。正在處理和排隊的請求都是 0、而且持續 --idle 秒，就呼叫一次 collective_rpc；
有新請求進來後重新計時，下一次閒置再呼叫一次。第一次有請求之前不呼叫。
  --mode release：呼叫 release，真的還記憶體（實驗組）
  --mode observe：呼叫 mem_stats，只記錄不還（對照組，兩組呼叫的時機和次數一樣）
每次呼叫寫一行 json 到 --out：{"t": unix 秒, "mode": ..., "result": collective_rpc 的回傳}
用法：python3 idle_release.py --port 20000 --idle 30 --mode release --out release.jsonl，被 kill 時結束。
"""
import argparse
import json
import time
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True)
p.add_argument("--idle", type=float, default=30, help="閒置幾秒才呼叫")
p.add_argument("--mode", choices=["release", "observe"], required=True)
p.add_argument("--out", required=True)
args = p.parse_args()
BASE = f"http://127.0.0.1:{args.port}"


def busy_requests() -> float | None:
    try:
        text = urllib.request.urlopen(f"{BASE}/metrics", timeout=5).read().decode()
    except OSError:
        return None
    n = 0.0
    for line in text.splitlines():
        if line.startswith(("vllm:num_requests_running", "vllm:num_requests_waiting")):
            n += float(line.rsplit(" ", 1)[1])
    return n


def rpc(method: str) -> dict:
    req = urllib.request.Request(f"{BASE}/collective_rpc", data=json.dumps({"method": method}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


last_busy = time.time()
called = True  # 第一次有請求之前不呼叫：只處理「壓測後」的閒置，壓測前的基準兩組才會一樣
with open(args.out, "a", buffering=1) as fh:
    while True:
        n = busy_requests()
        now = time.time()
        if n is None or n > 0:
            last_busy, called = now, False
        elif not called and now - last_busy >= args.idle:
            method = "release" if args.mode == "release" else "mem_stats"
            try:
                result = rpc(method)
            except OSError as e:
                result = {"error": str(e)}
            fh.write(json.dumps({"t": now, "mode": args.mode, "result": result}) + "\n")
            called = True
        time.sleep(1)
