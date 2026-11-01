#!/usr/bin/env python3
"""oversub-prep 的成功條件（#100）：
  1. prefill.csv 對 3B、7B 各有第 1 到 5 輪 × 6 種長度的量測，每次都量到時間
  2. 固定切分至少有一組撐住（fixed.txt 不是 none），那一組每個模型的 200 個請求全部成功、沒有模型掛掉。
     第一組（1 個 7B + 2 個 3B）撐不住是要量的結果，不算這次執行失敗
  3. 超賣那組 20 個動作（叫醒、休眠、壓測）全部成功，每次壓測 200 個請求全部成功，沒有模型掛掉
用法：python3 experiments/oversub-prep/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

LENGTHS = 6  # prefill.py 的 LENGTHS
RUNS = 5
CYCLE_BENCHES = ("2-7B-a", "3-7B-a", "3-3B-a", "4-7B-b", "4-3B-a", "5-7B-b", "5-3B-b")  # cycle.py 的 STEPS

c = Check()
rows = c.csv_rows("prefill.csv")
for model in ("3B", "7B"):
    got = [r for r in rows if r["model"] == model and r["run"] != "0" and float(r["seconds"]) > 0]
    c.require(len(got) == RUNS * LENGTHS, f"{model} prefill：量到 {len(got)} 次，應該 {RUNS * LENGTHS} 次")

fixed = (c.dir / "fixed.txt").read_text(encoding="utf-8").strip() if (c.dir / "fixed.txt").is_file() else "none"
if c.require(fixed in ("fixed", "fixed-two"), "兩種固定切分都撐不住（fixed.txt 是 none）"):
    names = ("7B-a", "3B-a", "3B-b") if fixed == "fixed" else ("7B-a", "3B-a")
    for name in names:
        c.bench_ok(f"{fixed}/bench-{name}.json", expected=200)
    c.launch_logs_ok(f"{fixed}/launch.log")

cycle = c.csv_rows("cycle/cycle.csv", expected=20)
for r in cycle:
    c.require(r["ok"] == "1", f"超賣步驟 {r['step']} {r['action']} {r['model']} 失敗")
for name in CYCLE_BENCHES:
    c.bench_ok(f"cycle/cycle-{name}.json", expected=200)
c.launch_logs_ok("cycle/launch.log")
c.finish()
