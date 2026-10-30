#!/usr/bin/env python3
"""kvcached-overhead 的成功條件：2 模式 x 3 輪 x 2 模型 x 4 速率 = 48 份壓測結果，每份的請求全部完成、
沒有失敗，而且每一輪都沒有模型中途掛掉。用法：python3 experiments/kvcached-overhead/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

DURATION = 30  # 跟 run.sbatch 一樣：每種速率送 rate*DURATION 個請求

c = Check()
for r in c.csv_rows("results.csv", expected=48):
    want = int(r["rate"]) * DURATION
    c.require(int(r["failed"]) == 0 and int(r["completed"]) == want,
              f"{r['mode']} 第 {r['round']} 輪 {r['model']} 每秒 {r['rate']} 個：完成 {r['completed']}、失敗 {r['failed']}，應該完成 {want}")
c.launch_logs_ok()
c.finish()
