#!/usr/bin/env python3
"""每 0.5 秒記一次 GPU 記憶體：nvidia-smi 看到的總用量，和 kvcached 自己回報的用量。

kvcached 把用量寫在 /dev/shm/<IPC 名稱>（多個 KV 群組時另有 <名稱>_g1 ...），內容是三個 int64：
上限、已用、預先配置，單位 byte。kvctl list 讀的就是這個。這裡直接讀檔，不 import kvcached，避免多開一份 CUDA。

用法：python3 sample.py <輸出 csv> --ipc <KVCACHED_IPC_NAME>，被 kill 時結束。
欄位：t（unix 秒）、smi_mib（這張卡上所有程式用量合計）、kvc_used_mib、kvc_prealloc_mib、kvc_limit_mib
"""
import argparse
import glob
import struct
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--ipc", required=True)
p.add_argument("--interval", type=float, default=0.5)
args = p.parse_args()

MIB = 1024 * 1024


def smi_mib() -> int:
    # Slurm job 裡只看得到分到的那張卡，所以全部加總就是這次實驗的用量。
    # vLLM 真正佔記憶體的是子程式 EngineCore，不是 vllm serve 本身，所以不用 pid 篩
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(x) for x in out.split() if x.strip().isdigit())


def kvc_mib() -> tuple[float, float, float]:
    limit = used = prealloc = 0
    for path in glob.glob(f"/dev/shm/{args.ipc}") + glob.glob(f"/dev/shm/{args.ipc}_g*"):
        try:
            with open(path, "rb") as fh:
                a, b, c = struct.unpack("<qqq", fh.read(24))
        except (OSError, struct.error):
            continue  # 模型還沒建好或已經關掉
        limit, used, prealloc = limit + a, used + b, prealloc + c
    return used / MIB, prealloc / MIB, limit / MIB


with open(args.out, "w", buffering=1) as fh:
    fh.write("t,smi_mib,kvc_used_mib,kvc_prealloc_mib,kvc_limit_mib\n")
    while True:
        t = time.time()
        used, prealloc, limit = kvc_mib()
        fh.write(f"{t:.3f},{smi_mib()},{used:.1f},{prealloc:.1f},{limit:.1f}\n")
        time.sleep(max(0.0, args.interval - (time.time() - t)))
