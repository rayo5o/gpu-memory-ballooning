#!/usr/bin/env python3
"""每 0.5 秒記一次：整張卡的用量、每個模型程式的用量、kvcached 自己回報的用量（issue #172）。

「差額」= 整張卡用量 − 所有程式加總，就是 #156 那約 6 GB 不屬於任何模型的部分。
vLLM 真正佔記憶體的是子程式 EngineCore，不是 launch.py 記下的 vllm serve 本身，
所以沿著父程式往上找，對到 endpoints.json 的 pid 才知道是哪個模型。
kvcached 的用量直接讀 /dev/shm/<IPC 名稱>（三個 int64：上限、已用、預先配置，單位 byte），做法同 experiments/memory-release/sample.py。

用法：python3 sampler.py <輸出 csv> --endpoints <endpoints.json> --ipc <KVCACHED_IPC_NAME>，被 kill 時結束。
endpoints.json 還沒出現時照樣記整張卡與程式加總，模型欄位留空。
欄位：t、gpu_used_mib（整張卡）、apps_mib（所有程式加總）、unmatched_mib（對不到模型的程式）、
      kvc_used_mib、kvc_prealloc_mib、kvc_limit_mib、mib_<模型名稱>（每個模型一欄）
"""
import argparse
import glob
import json
import struct
import subprocess
import time
from pathlib import Path

MIB = 1024 * 1024


def gpu_used_mib() -> int | None:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return sum(int(x) for x in out if x.isdigit()) if out else None


def apps() -> dict[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    found = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            found[int(parts[0])] = found.get(int(parts[0]), 0) + int(parts[1])
    return found


def parent(pid: int) -> int | None:
    try:
        # /proc/<pid>/stat 的第 4 欄是父程式；程式名稱可能有空格，所以從最後一個 ')' 之後切
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def owner(pid: int, model_pids: dict[int, str]) -> str | None:
    for _ in range(10):
        if pid in model_pids:
            return model_pids[pid]
        pid = parent(pid)
        if not pid or pid <= 1:
            return None
    return None


def kvc(ipc: str) -> tuple[float, float, float]:
    limit = used = prealloc = 0
    for path in glob.glob(f"/dev/shm/{ipc}") + glob.glob(f"/dev/shm/{ipc}_g*"):
        try:
            with open(path, "rb") as fh:
                a, b, c = struct.unpack("<qqq", fh.read(24))
        except (OSError, struct.error):
            continue
        limit, used, prealloc = limit + a, used + b, prealloc + c
    return used / MIB, prealloc / MIB, limit / MIB


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--endpoints", required=True)
    p.add_argument("--ipc", required=True)
    p.add_argument("--models", required=True, help="模型名稱，逗號分隔，決定 csv 的欄位")
    p.add_argument("--interval", type=float, default=0.5)
    args = p.parse_args()
    names = args.models.split(",")
    model_pids: dict[int, str] = {}

    with open(args.out, "w", buffering=1) as fh:
        fh.write(",".join(["t", "gpu_used_mib", "apps_mib", "unmatched_mib", "kvc_used_mib", "kvc_prealloc_mib",
                           "kvc_limit_mib"] + [f"mib_{n}" for n in names]) + "\n")
        while True:
            t = time.time()
            if not model_pids and Path(args.endpoints).is_file():
                try:
                    eps = json.loads(Path(args.endpoints).read_text(encoding="utf-8"))["models"]
                    model_pids = {m["pid"]: m["name"] for m in eps}
                except (OSError, ValueError, KeyError):
                    model_pids = {}
            per_model = dict.fromkeys(names, 0)
            unmatched = 0
            found = apps()
            for pid, mib in found.items():
                name = owner(pid, model_pids) if model_pids else None
                if name in per_model:
                    per_model[name] += mib
                else:
                    unmatched += mib
            gpu = gpu_used_mib()
            used, prealloc, limit = kvc(args.ipc)
            cols = [f"{t:.3f}", "" if gpu is None else str(gpu), str(sum(found.values())), str(unmatched),
                    f"{used:.1f}", f"{prealloc:.1f}", f"{limit:.1f}"]
            cols += [str(per_model[n]) if model_pids else "" for n in names]
            fh.write(",".join(cols) + "\n")
            time.sleep(max(0.0, args.interval - (time.time() - t)))


if __name__ == "__main__":
    main()
