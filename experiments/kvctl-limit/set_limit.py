#!/usr/bin/env python3
"""讀某個模型目前的 kvcached 用量，把它的 KV cache 上限設成用量的一部分（預設一半）。

用量 = kvcached 回報的「已用 + 預先配置」，讀 /dev/shm/<IPC 名稱>（格式同 release-share/sample_share.py）。
--apply：真的呼叫 `kvctl limit <IPC 名稱> <位元組>`；不加就只記錄「會設成多少」（對照組用）。
每次呼叫在 --out 加一行 json：t、mode、limit_before、used、prealloc、target（位元組）、rc、output。
用法：python3 set_limit.py --ipc <IPC 名稱> --out limit.jsonl [--fraction 0.5] [--apply]
"""
import argparse
import json
import struct
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("--ipc", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fraction", type=float, default=0.5)
p.add_argument("--apply", action="store_true")
args = p.parse_args()

t = time.time()
row = {"t": t, "mode": "apply" if args.apply else "dry-run", "ipc": args.ipc, "fraction": args.fraction}
try:
    with open(f"/dev/shm/{args.ipc}", "rb") as fh:
        limit_before, used, prealloc = struct.unpack("<qqq", fh.read(24))
except (OSError, struct.error) as exc:
    row.update(error=f"讀不到 /dev/shm/{args.ipc}：{exc}", rc=None)
else:
    target = int((used + prealloc) * args.fraction)
    row.update(limit_before=limit_before, used=used, prealloc=prealloc, target=target)
    if args.apply:
        r = subprocess.run(["kvctl", "limit", args.ipc, str(target)], capture_output=True, text=True, timeout=30)
        row.update(rc=r.returncode, output=(r.stdout + r.stderr).strip()[-500:])
    else:
        row["rc"] = 0
with open(args.out, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
print(json.dumps(row, ensure_ascii=False))
