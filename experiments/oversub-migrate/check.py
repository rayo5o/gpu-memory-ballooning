#!/usr/bin/env python3
"""oversub-migrate 的成功條件（#114）：
  1. 5 種設定 × 3 輪 × 4 種倍速 = 60 次重播都有摘要（只跑指定輪次時照 runs.txt 算），每次都把流量檔的請求全部送出（沒有重播端過載）
  2. 每一輪都沒有模型啟動失敗或中途掛掉，router 有決策紀錄，而且每次休眠、喚醒都成功（失敗代表記憶體預算估錯、喚醒時爆記憶體）
  3. 除了 router 主動拒絕（503）和固定切分沒放上卡的模型，沒有請求失敗：後端出錯（502）代表搬卡或喚醒時送錯地方
請求沒在 2 秒內回應、被拒絕，或搬卡次數是 0，是要量的結果，不算這次執行失敗。
用法：python3 experiments/oversub-migrate/check.py <結果資料夾>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

MODES = ("fixed", "naive", "paper", "migrate_lo", "migrate_hi")

c = Check()
runs_file = c.dir / "runs.txt"
if runs_file.is_file():
    RUNS = [(r.split(":")[0], int(r.split(":")[1])) for r in runs_file.read_text(encoding="utf-8").split()]
else:
    RUNS = [(mode, rnd) for mode in MODES for rnd in (1, 2, 3)]
trace = c.dir / "trace.jsonl"
want = sum(1 for line in trace.open(encoding="utf-8") if line.strip()) if trace.is_file() else None
c.require(want is not None, "缺少 trace.jsonl")
for r in c.csv_rows("results.csv", expected=4 * len(RUNS)):
    where = f"{r['mode']} 第 {r['round']} 輪 {r['speedup']} 倍速"
    c.require(int(r["total"]) == want, f"{where}：記錄 {r['total']} 個請求，流量檔有 {want} 個")
    c.require(int(r["overload"]) == 0, f"{where}：重播端過載 {r['overload']} 個請求沒送出")
for mode, rnd in RUNS:
    run = c.dir / f"{mode}-{rnd}"
    path = run / "router" / "events.jsonl"
    if not c.require(path.is_file() and path.stat().st_size > 0, f"{mode} 第 {rnd} 輪沒有 router 決策紀錄"):
        continue
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [e for e in events if e["event"] in ("wake", "sleep") and not e["ok"]]
    c.require(not bad, f"{mode} 第 {rnd} 輪有 {len(bad)} 次休眠或喚醒失敗，第一次：{bad[0] if bad else ''}")
    upstream = [e for e in events if e["event"] == "upstream_error"]
    c.require(not upstream, f"{mode} 第 {rnd} 輪有 {len(upstream)} 個請求後端出錯，第一個：{upstream[0] if upstream else ''}")
    for req in sorted(run.glob("scale-*/requests.jsonl")):
        failed = [x for x in map(json.loads, req.read_text(encoding="utf-8").splitlines())
                  if x["status"] != "ok" and x.get("http_status") != 503
                  and not (mode == "fixed" and x["status"] == "network_error")]
        c.require(not failed, f"{mode} 第 {rnd} 輪 {req.parent.name}：{len(failed)} 個請求失敗（不是被拒絕），"
                              f"第一個：{failed[0]['status'] if failed else ''} {failed[0].get('error') if failed else ''}")
c.launch_logs_ok()
c.finish()
