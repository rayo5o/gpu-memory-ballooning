#!/usr/bin/env python3
"""switch-cost 的成功條件：switch.csv 對 0.5B、1.5B、3B、7B 四種大小，五種必要做法各有第 1 到 5 次的量測，
每次都量到時間、搬卡期間至少到了 1 個請求。backup_l2 是探索，失敗只記下來，不算不通過。

搬卡期間的請求失敗是要觀察的結果（成員預期全部成功），不算實驗沒跑成功，這裡只印出來。
用法：python3 experiments/switch-cost/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

MODELS = ("0.5B", "1.5B", "3B", "7B")  # 跟 run.sbatch 的 MODELS 一樣
METHODS = ("inplace", "backup", "cold_cached", "cold_eager", "cold_nocache")
RUNS = 5  # measure.py 的 --runs 預設值

c = Check()
rows = c.csv_rows("switch.csv")
for model in MODELS:
    for method in METHODS:
        mine = [r for r in rows if r["model"] == model and r["method"] == method]
        got = sorted(int(r["run"]) for r in mine if r["total_s"] and float(r["total_s"]) > 0 and int(r["n_req"]) > 0)
        c.require(got == list(range(1, RUNS + 1)), f"{model} {method}：量到第 {got} 次，應該是第 1 到 {RUNS} 次")

fails = sum(int(r["n_fail"]) for r in rows if r["n_fail"])
print(f"資訊：搬卡期間的請求共失敗 {fails} 個")
for r in rows:
    if r["method"] == "backup_l2" and r["note"].startswith("失敗"):
        print(f"資訊：{r['model']} backup_l2 {r['note']}")
c.finish()
