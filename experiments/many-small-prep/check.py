#!/usr/bin/env python3
"""many-small-prep 的成功條件（#174）：
  1. 固定切分至少有一組撐住（fixed.txt 是 fixed-8、fixed-7 或 fixed-6），那一組每個模型的 200 個請求全部成功、沒有模型掛掉。
     比它多的組撐不住是要量的結果，不算這次執行失敗
  2. 超賣那組 24 個動作（叫醒、休眠、壓測）全部成功，每次壓測 200 個請求全部成功，沒有模型掛掉
用法：python3 experiments/many-small-prep/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

CYCLE_ROWS = 24  # cycle.py：開頭、結尾全睡著各 1 筆，3 步各「叫醒 + 壓測 + 壓測後 + 休眠」共 8、6、8 筆
CYCLE_BENCHES = [f"{step}-m{i}" for step, first in (("2", 0), ("3", 2), ("4", 4)) for i in range(first, first + 4)]

c = Check()
fixed = (c.dir / "fixed.txt").read_text(encoding="utf-8").strip() if (c.dir / "fixed.txt").is_file() else "none"
if c.require(fixed in ("fixed-8", "fixed-7", "fixed-6"), "8、7、6 個的固定切分都撐不住（fixed.txt 是 none）"):
    for i in range(int(fixed.split("-")[1])):
        c.bench_ok(f"{fixed}/bench-m{i}.json", expected=200)
    c.launch_logs_ok(f"{fixed}/launch.log")

cycle = c.csv_rows("cycle/cycle.csv", expected=CYCLE_ROWS)
for r in cycle:
    c.require(r["ok"] == "1", f"超賣步驟 {r['step']} {r['action']} {r['model']} 失敗")
for name in CYCLE_BENCHES:
    c.bench_ok(f"cycle/cycle-{name}.json", expected=200)
c.launch_logs_ok("cycle/launch.log")
c.finish()
