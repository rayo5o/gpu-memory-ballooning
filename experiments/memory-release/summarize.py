#!/usr/bin/env python3
"""把每一輪的 mem.csv 和壓測結果整理成 results.csv，畫圖和寫摘要直接讀它。

每一輪取三個時間點的記憶體（MiB，取該時段中位數，避開單一取樣的雜訊）：
  base：壓測前閒置的最後 10 秒
  peak：壓測開始到結束之間的最大值
  end：壓測後閒置的最後 10 秒
每個時間點記三個數：smi（nvidia-smi 總用量）、kvc（kvcached 已用 + 預先配置）、other（smi - kvc，kvcached 管不到的部分）。
用法：python3 summarize.py <結果資料夾>
"""
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "phases.txt").is_file()):
    arm, rnd = d.name.rsplit("-", 1)
    phases = {name: float(t) for t, name in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
    with open(d / "mem.csv", newline="") as fh:
        mem = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    for r in mem:
        r["smi"] = r["smi_mib"]
        r["kvc"] = r["kvc_used_mib"] + r["kvc_prealloc_mib"]
        r["other"] = r["smi_mib"] - r["kvc"]

    def window(lo, hi):
        return [r for r in mem if lo <= r["t"] < hi]

    if "end" not in phases:
        continue  # 這一輪沒跑完，check.py 會因為筆數不足擋下
    base = window(phases["burst"] - 10, phases["burst"])
    during = window(phases["burst"], phases["idle_after"])
    end = window(phases["end"] - 10, phases["end"])
    row = {"arm": arm, "round": int(rnd)}
    bench = json.loads((d / "burst.json").read_text()) if (d / "burst.json").is_file() else {}
    row["completed"], row["failed"] = bench.get("completed"), bench.get("failed")
    for key in ("smi", "kvc", "other"):
        row[f"base_{key}"] = round(statistics.median(r[key] for r in base)) if base else None
        row[f"peak_{key}"] = round(max(r[key] for r in during)) if during else None
        row[f"end_{key}"] = round(statistics.median(r[key] for r in end)) if end else None
    rows.append(row)

rows.sort(key=lambda r: (r["arm"], r["round"]))
fields = ["arm", "round", "completed", "failed"] + [f"{w}_{k}" for k in ("smi", "kvc", "other") for w in ("base", "peak", "end")]
with open(root / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"results.csv：{len(rows)} 筆（預期 3 設定 x 3 輪 = 9 筆）")
