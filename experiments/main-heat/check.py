#!/usr/bin/env python3
"""main-heat 的成功條件（#150）：
  1. 3 種門檻 × 3 輪 × 4 種倍速 = 36 次重播都有摘要，每次都把流量檔的請求全部送出（沒有重播端過載）
  2. 每一輪都沒有模型啟動失敗或中途掛掉
  3. 每一輪都有 router 決策紀錄，每次休眠、喚醒都成功（失敗代表換人時記憶體沒還乾淨、喚醒時爆記憶體）
  4. 每一輪都至少有一次照熱度換人（make_room 帶 preempted），否則新規則根本沒生效，比不出差別。
     流量檔裡同卡兩個 7B 的 30 秒熱度，大多時間差距都超過 100%，三種門檻都應該觸發
請求沒在 2 秒內回應或逾時，是要量的結果，不算這次執行失敗。
用法：python3 experiments/main-heat/check.py <結果資料夾>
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
for r in c.csv_rows("results.csv", expected=36):
    where = f"{r['mode']} 第 {r['round']} 輪 {r['speedup']} 倍速"
    c.require(int(r["total"]) == want, f"{where}：記錄 {r['total']} 個請求，流量檔有 {want} 個")
    c.require(int(r["overload"]) == 0, f"{where}：重播端過載 {r['overload']} 個請求沒送出")
for t in (20, 50, 100):
    for rnd in (1, 2, 3):
        where = f"門檻 {t}% 第 {rnd} 輪"
        path = c.dir / f"heat_t{t}-{rnd}" / "router" / "events.jsonl"
        if not c.require(path.is_file() and path.stat().st_size > 0, f"{where}沒有 router 決策紀錄"):
            continue
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        bad = [e for e in events if e["event"] in ("wake", "sleep") and not e["ok"]]
        c.require(not bad, f"{where}有 {len(bad)} 次休眠或喚醒失敗，第一次：{bad[0] if bad else ''}")
        swaps = sum(1 for e in events if e["event"] == "make_room" and e.get("preempted"))
        c.require(swaps > 0, f"{where}一次都沒有照熱度換人，新規則沒有生效")
c.launch_logs_ok()
c.finish()
