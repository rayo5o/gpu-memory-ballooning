#!/usr/bin/env python3
"""kvcached-overhead-fixed40 的成功條件：3 輪 x 2 模型 = 6 份壓測結果，每份 1,200 個請求全部完成、
沒有失敗，而且每一輪都沒有模型中途掛掉。用法：python3 experiments/kvcached-overhead-fixed40/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

WANT = 40 * 30  # 跟 run.sbatch 一樣：每秒 40 個請求、30 秒

c = Check()
for r in c.csv_rows("results.csv", expected=6):
    c.require(int(r["failed"]) == 0 and int(r["completed"]) == WANT,
              f"第 {r['round']} 輪 {r['model']}：完成 {r['completed']}、失敗 {r['failed']}，應該完成 {WANT}")
c.launch_logs_ok()
c.finish()
