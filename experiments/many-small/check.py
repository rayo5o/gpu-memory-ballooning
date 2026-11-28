#!/usr/bin/env python3
"""many-small 的成功條件（#174）：
  1. 4 種做法 × 3 輪 × 4 種倍速 = 48 次重播都有摘要（只跑指定輪次時照 runs.txt 算），每次都把流量檔的請求全部送出（沒有重播端過載）
  2. 每一輪都沒有模型啟動失敗或中途掛掉
  3. naive、paper、heat 每一輪都有 router 決策紀錄，每次休眠、喚醒都成功（失敗代表記憶體預算估錯、喚醒時爆記憶體），
     而且沒有請求被送錯地方（upstream_error）
  4. 每一輪至少有一次同卡同時醒著 4 個模型，否則這次要測的「同卡醒著的模型變多」根本沒發生
  5. heat 每一輪都至少有一次照熱度換人（make_room 帶 preempted），否則規則沒生效
請求沒在 2 秒內回應、逾時，或 fixed 沒放上卡的模型收到的請求失敗，是要量的結果，不算這次執行失敗。
用法：python3 experiments/many-small/check.py <結果資料夾>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

MODES = ("fixed", "naive", "paper", "heat")
MIN_AWAKE = 4


def max_awake_per_gpu(events: list[dict], gpu_of: dict[str, int]) -> int:
    """照 router 的 wake、sleep 紀錄重演，回傳任一張卡同時醒著最多幾個模型。開始時全部睡著。"""
    awake: dict[int, set] = {}
    best = 0
    for e in events:
        if e["event"] not in ("wake", "sleep") or not e.get("ok") or e.get("model") not in gpu_of:
            continue
        s = awake.setdefault(gpu_of[e["model"]], set())
        (s.add if e["event"] == "wake" else s.discard)(e["model"])
        best = max(best, len(s))
    return best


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
    if mode == "fixed":
        continue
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
    models_file = run / "models.yaml"
    if c.require(models_file.is_file(), f"{where}缺少 models.yaml"):
        gpu_of = {}
        for line in models_file.read_text(encoding="utf-8").splitlines():
            if "name:" in line and "gpu:" in line:
                gpu_of[line.split("name:")[1].split(",")[0].strip()] = int(line.split("gpu:")[1].split(",")[0])
        most = max_awake_per_gpu(events, gpu_of)
        c.require(most >= MIN_AWAKE, f"{where}同卡最多只同時醒著 {most} 個模型，沒達到 {MIN_AWAKE} 個")
    if mode == "heat":
        swaps = sum(1 for e in events if e["event"] == "make_room" and e.get("preempted"))
        c.require(swaps > 0, f"{where}一次都沒有照熱度換人，新規則沒有生效")
c.launch_logs_ok()
c.finish()
