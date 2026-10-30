#!/usr/bin/env python3
"""wake-latency 的成功條件（取自 #60 的「怎麼判斷跑成功」）：wake.csv 對 0.5B、1.5B、3B、7B 四種大小，
各有第 1 到 5 次的 wake 和 cold 量測，而且每次都量到時間。run=0 是暖機，不算。
用法：python3 experiments/wake-latency/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

MODELS = ("0.5B", "1.5B", "3B", "7B")  # 跟 run.sbatch 的 MODELS 一樣
RUNS = 5  # measure.py 的 --runs 預設值

c = Check()
rows = c.csv_rows("wake.csv")
for model in MODELS:
    for method in ("wake", "cold"):
        got = sorted(int(r["run"]) for r in rows if r["model"] == model and r["method"] == method and r["run"] != "0"
                     and r["total_s"] and float(r["total_s"]) > 0)
        c.require(got == list(range(1, RUNS + 1)), f"{model} {method}：量到第 {got} 次，應該是第 1 到 {RUNS} 次")
c.finish()
