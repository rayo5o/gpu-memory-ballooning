#!/usr/bin/env python3
"""超賣時「輪流休眠、喚醒」在真的 GPU 上行不行（issue #100）。

launch.py 先在同一張卡開 2 個 7B、2 個 3B（kvcached、休眠模式、就緒後立刻休眠），權重加起來約 40 GB，超過卡的 32 GB。
本程式照下面的順序叫醒、壓測、休眠，每個動作之後記整張卡用掉多少記憶體，看休眠是不是真的把記憶體還出來、
壓測後 PyTorch 留著的記憶體會不會擋住下一個模型醒來。#102 實測一張卡同時最多醒著 1 個 7B + 1 個 3B，
所以每一步最多醒著兩個，跟主實驗的讓位一樣先睡後醒：

  1. 全部睡著
  2. 叫醒 7B-a，單獨壓測，再讓它休眠
  3. 叫醒 7B-a、3B-a，兩個一起壓測，7B-a 休眠
  4. 叫醒 7B-b（換掉 7B），7B-b 和 3B-a 一起壓測，3B-a 休眠
  5. 叫醒 3B-b（換掉 3B），7B-b 和 3B-b 一起壓測，全部休眠
  6. 全部睡著

有一次叫醒失敗就停下來（不壓測醒不來的模型），每次壓測最多等 10 分鐘。

結果寫到 <out>/cycle.csv：step, action, model, ok, seconds, gpu_mib。壓測結果是 <out>/cycle-<step>-<模型>.json。

用法：python3 experiments/oversub-prep/cycle.py --endpoints <launch 的 endpoints.json> --gpu 0 --out <資料夾>
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STEPS = [
    ("2", ["7B-a"], ["7B-a"], ["7B-a"]),  # (步驟, 叫醒, 壓測, 結束時休眠)
    ("3", ["7B-a", "3B-a"], ["7B-a", "3B-a"], ["7B-a"]),
    ("4", ["7B-b"], ["7B-b", "3B-a"], ["3B-a"]),
    ("5", ["3B-b"], ["7B-b", "3B-b"], ["7B-b", "3B-b"]),
]
BENCH_TIMEOUT_S = 600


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
            if not ok:
                f.close()
                sys.exit(f"步驟 {step} 叫醒 {name} 失敗，停止")
        procs = [(name, bench(models[name], args.out, step)) for name in load]
        t = time.perf_counter()
        for name, p in procs:
            try:
                p.wait(max(1.0, BENCH_TIMEOUT_S - (time.perf_counter() - t)))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        row(step, "bench_done", "+".join(load), all(p.returncode == 0 for _, p in procs), time.perf_counter() - t)
        time.sleep(5)
        row(step, "after_bench_idle")
        for name in sleep:
            ok, s = power(models[name]["url"], "/sleep?level=1")
            row(step, "sleep", name, ok, s)
    row("6", "all_asleep")
    f.close()


if __name__ == "__main__":
    main()
