#!/usr/bin/env python3
"""chutes-oversub 的成功條件（#171）：
  1. 4 種做法 × 3 輪 × 4 種倍速 = 48 次重播都有摘要，每次都把流量檔的請求全部送出（沒有重播端過載）
  2. 流量檔是 traces/chutes-4gpu.jsonl（請求數一樣），不是不小心跑了舊的 real-4gpu.jsonl
  3. 每一輪都沒有模型啟動失敗或中途掛掉
  4. naive、paper、heat_t50 每一輪都有 router 決策紀錄，而且每次休眠、喚醒都成功（失敗代表記憶體預算估錯、喚醒時爆記憶體）
  5. heat_t50 每一輪都至少有一次照熱度換人（make_room 帶 preempted），否則照熱度讓位根本沒生效
請求沒在 2 秒內回應、逾時，或 fixed 沒放上卡的模型收到的請求失敗，是要量的結果，不算這次執行失敗。
用法：python3 experiments/chutes-oversub/check.py <結果資料夾>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
trace = c.dir / "trace.jsonl"
want = sum(1 for line in trace.open(encoding="utf-8") if line.strip()) if trace.is_file() else None
c.require(want is not None, "缺少 trace.jsonl")


def requests(path: Path) -> list[tuple]:
    """每個請求的 (編號, 模型, 到達時間)；兩份流量檔的編號都從 1 開始，只比編號分不出來。"""
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return [(r["request_id"], r["model"], r["arrival_s"]) for r in rows]


if want is not None:
    c.require(requests(trace) == requests(ROOT / "traces" / "chutes-4gpu.jsonl"),
              "trace.jsonl 跟 traces/chutes-4gpu.jsonl 的請求不一樣，可能跑錯流量檔")
rows = c.csv_rows("results.csv", expected=48)
modes = {r["mode"] for r in rows}
c.require(not rows or modes == {"fixed", "naive", "paper", "heat_t50"}, f"results.csv 的做法是 {sorted(modes)}")
for r in rows:
    where = f"{r['mode']} 第 {r['round']} 輪 {r['speedup']} 倍速"
    c.require(int(r["total"]) == want, f"{where}：記錄 {r['total']} 個請求，流量檔有 {want} 個")
    c.require(int(r["overload"]) == 0, f"{where}：重播端過載 {r['overload']} 個請求沒送出")
for policy in ("naive", "paper", "heat_t50"):
    for rnd in (1, 2, 3):
        where = f"{policy} 第 {rnd} 輪"
        path = c.dir / f"{policy}-{rnd}" / "router" / "events.jsonl"
        if not c.require(path.is_file() and path.stat().st_size > 0, f"{where}沒有 router 決策紀錄"):
            continue
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        bad = [e for e in events if e["event"] in ("wake", "sleep") and not e["ok"]]
        c.require(not bad, f"{where}有 {len(bad)} 次休眠或喚醒失敗，第一次：{bad[0] if bad else ''}")
        if policy == "heat_t50":
            swaps = sum(1 for e in events if e["event"] == "make_room" and e.get("preempted"))
            c.require(swaps > 0, f"{where}一次都沒有照熱度換人，照熱度讓位沒有生效")
c.launch_logs_ok()
c.finish()
