#!/usr/bin/env python3
"""oversub-release 的成功條件（#173，4 張 5090）：
  1. naive、heat_t50 × 3 輪 × 4 種倍速 = 24 次重播都有摘要（只跑指定輪次時照 runs.txt 算），每次都把流量檔的請求全部送出（沒有重播端過載）
  2. 每一輪都沒有模型啟動失敗或中途掛掉，router 有決策紀錄，而且每次休眠、喚醒都成功。
     這是這張任務要驗證的事：喚醒前先看實際記憶體，就不該再有喚醒爆記憶體
  3. 除了 router 主動拒絕（503），沒有請求失敗：後端出錯（502）代表換人時送錯地方
  4. 新功能有生效：每一輪都有喚醒前檢查（mem_check），release 至少成功一次且從沒失敗（失敗代表 mem_ext 沒載入）
  5. heat_t50 每一輪都至少有一次照熱度換人（make_room 帶 preempted）
請求沒在 2 秒內回應、被拒絕、或喚醒因實際記憶體不夠而延後（mem_check 的 ok 是 false），是要量的結果，不算這次執行失敗。
用法：python3 experiments/oversub-release/check.py <結果資料夾>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
runs_file = c.dir / "runs.txt"
if runs_file.is_file():
    RUNS = [(r.split(":")[0], int(r.split(":")[1])) for r in runs_file.read_text(encoding="utf-8").split()]
else:
    RUNS = [(mode, rnd) for mode in ("naive", "heat_t50") for rnd in (1, 2, 3)]
trace = c.dir / "trace.jsonl"
want = sum(1 for line in trace.open(encoding="utf-8") if line.strip()) if trace.is_file() else None
c.require(want is not None, "缺少 trace.jsonl")
for r in c.csv_rows("results.csv", expected=4 * len(RUNS)):
    where = f"{r['mode']} 第 {r['round']} 輪 {r['speedup']} 倍速"
    c.require(int(r["total"]) == want, f"{where}：記錄 {r['total']} 個請求，流量檔有 {want} 個")
    c.require(int(r["overload"]) == 0, f"{where}：重播端過載 {r['overload']} 個請求沒送出")
for mode, rnd in RUNS:
    where = f"{mode} 第 {rnd} 輪"
    run = c.dir / f"{mode}-{rnd}"
    path = run / "router" / "events.jsonl"
    if not c.require(path.is_file() and path.stat().st_size > 0, f"{where}沒有 router 決策紀錄"):
        continue
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [e for e in events if e["event"] in ("wake", "sleep") and not e["ok"]]
    c.require(not bad, f"{where}有 {len(bad)} 次休眠或喚醒失敗，第一次：{bad[0] if bad else ''}")
    upstream = [e for e in events if e["event"] == "upstream_error"]
    c.require(not upstream, f"{where}有 {len(upstream)} 個請求後端出錯，第一個：{upstream[0] if upstream else ''}")
    checks = [e for e in events if e["event"] == "mem_check"]
    c.require(bool(checks), f"{where}沒有任何喚醒前檢查（mem_check），--wake-margin-gib 沒有生效")
    releases = [e for e in events if e["event"] == "release"]
    failed = [e for e in releases if not e["ok"]]
    c.require(any(e["ok"] for e in releases), f"{where}一次 release 都沒成功，--idle-release-s 或 mem_ext 沒有生效")
    c.require(not failed, f"{where}有 {len(failed)} 次 release 失敗，第一次：{failed[0] if failed else ''}")
    swaps = sum(1 for e in events if e["event"] == "make_room" and e.get("preempted"))
    c.require(swaps > 0 or mode == "naive", f"{where}一次都沒有照熱度換人，heat 沒有生效")
    for req in sorted(run.glob("scale-*/requests.jsonl")):
        failed = [x for x in map(json.loads, req.read_text(encoding="utf-8").splitlines())
                  if x["status"] != "ok" and x.get("http_status") != 503]
        c.require(not failed, f"{where} {req.parent.name}：{len(failed)} 個請求失敗（不是被拒絕），"
                              f"第一個：{failed[0]['status'] if failed else ''} {failed[0].get('error') if failed else ''}")
c.launch_logs_ok()
c.finish()
