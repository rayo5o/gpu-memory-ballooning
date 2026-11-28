#!/usr/bin/env python3
"""8 個 1.5B 擠一張卡、每次醒著 4 個，輪流休眠、喚醒在真的 GPU 上行不行（issue #174）。

launch.py 先在同一張卡開 8 個 1.5B（m0 到 m7，kvcached、休眠模式、就緒後立刻休眠）。
本程式照下面的順序叫醒、壓測、休眠，每個動作之後記整張卡用掉多少記憶體。
看三件事：8 個全睡著佔多少、同時醒著 4 個一起壓測時最高用到多少（還剩多少給第 5 個）、換人時休眠有沒有把記憶體還出來。
跟 router 的讓位一樣先睡後醒，一次只做一個動作：

  1. 全部睡著
  2. 叫醒 m0 到 m3，4 個一起壓測，m0、m1 休眠
  3. 叫醒 m4、m5，m2 到 m5 一起壓測，m2、m3 休眠
  4. 叫醒 m6、m7，m4 到 m7 一起壓測，全部休眠
  5. 全部睡著（用過之後，跟第 1 步比多留了多少）

有一次叫醒失敗就停下來（不壓測醒不來的模型），每次壓測最多等 10 分鐘。

結果寫到 <out>/cycle.csv：step, action, model, ok, seconds, gpu_mib。壓測結果是 <out>/cycle-<step>-<模型>.json。

用法：python3 experiments/many-small-prep/cycle.py --endpoints <launch 的 endpoints.json> --gpu 0 --out <資料夾>
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STEPS = [  # (步驟, 叫醒, 壓測, 結束時休眠)
    ("2", ["m0", "m1", "m2", "m3"], ["m0", "m1", "m2", "m3"], ["m0", "m1"]),
    ("3", ["m4", "m5"], ["m2", "m3", "m4", "m5"], ["m2", "m3"]),
    ("4", ["m6", "m7"], ["m4", "m5", "m6", "m7"], ["m4", "m5", "m6", "m7"]),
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
    # 跟 #105 oversub-prep 相同的負載（輸入 512、輸出 128、每秒 8 個），4 個一起壓就是每秒 32 個請求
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
    row("5", "all_asleep")
    f.close()


if __name__ == "__main__":
    main()
