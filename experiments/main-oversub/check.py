#!/usr/bin/env python3
"""main-oversub 的成功條件（#100）：
  1. 4 種做法 × 3 輪 × 4 種倍速 = 48 次重播都有摘要，每次都把流量檔的請求全部送出（沒有重播端過載）
  2. 每一輪都沒有模型啟動失敗或中途掛掉
  3. naive、paper、author 每一輪都有 router 決策紀錄，而且每次休眠、喚醒都成功（失敗代表記憶體預算估錯、喚醒時爆記憶體）
請求沒在 2 秒內回應、逾時，或 fixed 沒放上卡的模型收到的請求失敗，是要量的結果，不算這次執行失敗。
用法：python3 experiments/main-oversub/check.py <結果資料夾>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
trace = c.dir / "trace.jsonl"
want = sum(1 for line in trace.open(encoding="utf-8") if line.strip()) if trace.is_file() else None
c.require(want is not None, "缺少 trace.jsonl")
for r in c.csv_rows("results.csv", expected=48):
    where = f"{r['mode']} 第 {r['round']} 輪 {r['speedup']} 倍速"
    c.require(int(r["total"]) == want, f"{where}：記錄 {r['total']} 個請求，流量檔有 {want} 個")
    c.require(int(r["overload"]) == 0, f"{where}：重播端過載 {r['overload']} 個請求沒送出")
for policy in ("naive", "paper", "author"):
    for rnd in (1, 2, 3):
        path = c.dir / f"{policy}-{rnd}" / "router" / "events.jsonl"
        if not c.require(path.is_file() and path.stat().st_size > 0, f"{policy} 第 {rnd} 輪沒有 router 決策紀錄"):
            continue
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        bad = [e for e in events if e["event"] in ("wake", "sleep") and not e["ok"]]
        c.require(not bad, f"{policy} 第 {rnd} 輪有 {len(bad)} 次休眠或喚醒失敗，第一次：{bad[0] if bad else ''}")
c.launch_logs_ok()
c.finish()
