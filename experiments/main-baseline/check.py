#!/usr/bin/env python3
"""main-baseline 的成功條件：2 模式 x 3 輪 x 4 種倍速 = 24 次重播都有摘要，每次都把流量檔的請求全部送出
（沒有重播端過載），而且每一輪都沒有模型啟動失敗或中途掛掉。
請求沒在 2 秒內回應、或逾時失敗，是要量的結果，不算這次執行失敗。
用法：python3 experiments/main-baseline/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
trace = c.dir / "trace.jsonl"
want = sum(1 for line in trace.open(encoding="utf-8") if line.strip()) if trace.is_file() else None
c.require(want is not None, "缺少 trace.jsonl")
for r in c.csv_rows("results.csv", expected=24):
    where = f"{r['mode']} 第 {r['round']} 輪 {r['speedup']} 倍速"
    c.require(int(r["total"]) == want, f"{where}：記錄 {r['total']} 個請求，流量檔有 {want} 個")
    c.require(int(r["overload"]) == 0, f"{where}：重播端過載 {r['overload']} 個請求沒送出")
c.launch_logs_ok()
c.finish()
