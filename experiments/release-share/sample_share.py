#!/usr/bin/env python3
"""每 0.5 秒記一次同一張卡上每個程式的 GPU 記憶體，以及兩個模型各自的 kvcached 用量。

mem.csv：每行「unix 秒,PID,MiB」，沒有表頭，跟 smoke-test 一樣，dashboard/make_replay.py 可以直接回放。
kvc.csv：t,kvc_A_mib,kvc_B_mib（kvcached 已用 + 預先配置，讀 /dev/shm/<IPC 名稱>，同 memory-release/sample.py）。
用法：python3 sample_share.py <輸出資料夾> --ipc-a <A 的 IPC 名稱> --ipc-b <B 的 IPC 名稱>，被 kill 時結束。
"""
import argparse
import glob
import struct
import subprocess
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--ipc-a", required=True)
p.add_argument("--ipc-b", required=True)
p.add_argument("--interval", type=float, default=0.5)
args = p.parse_args()
MIB = 1024 * 1024


def per_pid() -> list[tuple[str, str]]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [tuple(x.strip() for x in line.split(",")) for line in out.splitlines() if line.count(",") == 1]


def kvc_mib(ipc: str) -> float:
    total = 0
    for path in glob.glob(f"/dev/shm/{ipc}") + glob.glob(f"/dev/shm/{ipc}_g*"):
        try:
            with open(path, "rb") as fh:
                _, used, prealloc = struct.unpack("<qqq", fh.read(24))
        except (OSError, struct.error):
            continue  # 模型還沒建好或已經關掉
        total += used + prealloc
    return total / MIB


out = Path(args.out)
with open(out / "mem.csv", "w", buffering=1) as mem, open(out / "kvc.csv", "w", buffering=1) as kvc:
    kvc.write("t,kvc_A_mib,kvc_B_mib\n")
    while True:
        t = time.time()
        for pid, mib in per_pid():
            mem.write(f"{t:.3f},{pid}, {mib}\n")
        kvc.write(f"{t:.3f},{kvc_mib(args.ipc_a):.1f},{kvc_mib(args.ipc_b):.1f}\n")
        time.sleep(max(0.0, args.interval - (time.time() - t)))
