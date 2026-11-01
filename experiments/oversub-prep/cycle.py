#!/usr/bin/env python3
"""超賣時「輪流休眠、喚醒」在真的 GPU 上行不行（issue #100）。

launch.py 先在同一張卡開 2 個 7B、2 個 3B（kvcached、休眠模式、就緒後立刻休眠），權重加起來約 40 GB，超過卡的 32 GB。
本程式照下面的順序叫醒、壓測、休眠，每個動作之後記整張卡用掉多少記憶體，看休眠是不是真的把記憶體還出來、
壓測後 PyTorch 留著的記憶體會不會擋住下一個模型醒來：

  1. 全部睡著
  2. 叫醒 7B-a，單獨壓測，再讓它休眠
  3. 叫醒 7B-a、3B-a、3B-b，三個一起壓測
  4. 7B-a 休眠，叫醒 7B-b（輪替的情境），7B-b 和 3B-a 一起壓測
  5. 全部休眠

結果寫到 <out>/cycle.csv：step, action, model, ok, seconds, gpu_mib。壓測結果是 <out>/cycle-<step>-<模型>.json。

用法：python3 experiments/oversub-prep/cycle.py --endpoints <launch 的 endpoints.json> --gpu 0 --out <資料夾>
"""
import argparse
import csv
import json
import subprocess
import time
import urllib.request
from pathlib import Path

STEPS = [
    ("2", ["7B-a"], ["7B-a"], ["7B-a"]),  # (步驟, 叫醒, 壓測, 結束時休眠)
    ("3", ["7B-a", "3B-a", "3B-b"], ["7B-a", "3B-a", "3B-b"], ["7B-a"]),
    ("4", ["7B-b"], ["7B-b", "3B-a"], ["7B-b", "3B-a", "3B-b"]),
]


def gpu_mib(gpu: str) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", gpu],
                         capture_output=True, text=True)
    return int(out.stdout.strip())


def power(url: str, path: str) -> tuple[bool, float]:
    t = time.perf_counter()
    try:
        req = urllib.request.Request(url + path, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=300) as r:
            ok = r.status < 300
    except OSError:
        ok = False
    return ok, time.perf_counter() - t


def bench(m: dict, out: Path, step: str) -> subprocess.Popen:
    # 輸入、輸出長度和速率接近主實驗 8 倍速時最熱門模型的負載，再加重一些
    return subprocess.Popen(
        ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", m["url"], "--model", m["model"],
         "--served-model-name", m["name"], "--dataset-name", "random", "--random-input-len", "512",
         "--random-output-len", "128", "--ignore-eos", "--num-prompts", "200", "--request-rate", "8",
         "--save-result", "--result-dir", str(out), "--result-filename", f"cycle-{step}-{m['name']}.json"],
        stdout=open(out / f"cycle-{step}-{m['name']}.log", "w"), stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoints", type=Path, required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    models = {m["name"]: m for m in json.loads(args.endpoints.read_text(encoding="utf-8"))["models"]}

    f = open(args.out / "cycle.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["step", "action", "model", "ok", "seconds", "gpu_mib"])

    def row(step, action, model="", ok=True, seconds=0.0):
        w.writerow([step, action, model, int(ok), round(seconds, 3), gpu_mib(args.gpu)])
        f.flush()
        print(f"[{time.strftime('%T')}] 步驟 {step} {action} {model}：{'成功' if ok else '失敗'}", flush=True)

    row("1", "all_asleep")
    for step, wake, load, sleep in STEPS:
        for name in wake:
            ok, s = power(models[name]["url"], "/wake_up")
            row(step, "wake", name, ok, s)
        procs = [(name, bench(models[name], args.out, step)) for name in load]
        t = time.perf_counter()
        for name, p in procs:
            p.wait()
        row(step, "bench_done", "+".join(load), all(p.returncode == 0 for _, p in procs), time.perf_counter() - t)
        time.sleep(5)
        row(step, "after_bench_idle")
        for name in sleep:
            ok, s = power(models[name]["url"], "/sleep?level=1")
            row(step, "sleep", name, ok, s)
    row("5", "all_asleep")
    f.close()


if __name__ == "__main__":
    main()
