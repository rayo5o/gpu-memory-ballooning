#!/usr/bin/env python3
"""prefill-small 的成功條件（#170）：
  1. prefill.csv 對 0.5B、1.5B 各有第 1 到 5 輪 × 6 種長度的量測，每次都量到時間
  2. 每次量到的輸入長度跟送出的一樣（伺服器沒有截斷）
  3. prefill_fit.csv 兩個模型都算出正的速度
用法：python3 experiments/prefill-small/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

LENGTHS = ("64", "128", "256", "512", "1024", "2000")  # prefill.py 的 LENGTHS
RUNS = 5
MODELS = ("0.5B", "1.5B")

c = Check()
rows = c.csv_rows("prefill.csv")
for model in MODELS:
    got = [r for r in rows if r["model"] == model and r["run"] != "0" and float(r["seconds"]) > 0]
    c.require(len(got) == RUNS * len(LENGTHS), f"{model} prefill：量到 {len(got)} 次，應該 {RUNS * len(LENGTHS)} 次")
    lengths = sorted({r["prompt_tokens"] for r in got}, key=int)
    c.require(lengths == list(LENGTHS), f"{model} 量到的輸入長度是 {lengths}，應該是 {list(LENGTHS)}")

fits = {r["model"]: r for r in c.csv_rows("prefill_fit.csv")}
for model in MODELS:
    c.require(model in fits and float(fits[model]["tokens_per_s"]) > 0, f"{model} 沒有算出 prefill 速度")
c.finish()
