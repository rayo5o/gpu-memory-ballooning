#!/usr/bin/env python3
"""memory-release 的成功條件：3 設定 x 3 輪 = 9 筆，每輪 400 個請求全部完成、模型沒有中途掛掉，
而且有讀到 kvcached 自己回報的用量（讀不到就無法把總用量拆成 kvcached 和其他兩部分）。
用法：python3 experiments/memory-release/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
for r in c.csv_rows("results.csv", expected=9):
    name = f"{r['arm']} 第 {r['round']} 輪"
    c.require(r["failed"] == "0" and r["completed"] == "400",
              f"{name}：完成 {r['completed']}、失敗 {r['failed']}，應該完成 400")
    c.require(r["peak_kvc"] not in ("", None) and float(r["peak_kvc"]) > 0,
              f"{name}：沒讀到 kvcached 回報的用量，無法拆分記憶體")
for died in sorted(c.dir.glob("*/died.txt")):
    c.require(False, died.read_text(encoding="utf-8").strip())
c.finish()
