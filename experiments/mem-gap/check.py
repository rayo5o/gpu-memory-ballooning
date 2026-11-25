#!/usr/bin/env python3
"""mem-gap 的成功條件（issue #172）：
- 2 組 × 3 輪 = 6 輪都有開起模型，rounds.csv 有 6 列
- 每輪都有記到整張卡和每個模型的用量（缺一個就算不出差額）、PyTorch 回報的用量
- 每輪要嘛 8 圈全部跑完，要嘛有模型掛掉而且 server log 裡找得到爆記憶體：
  爆記憶體是這個實驗想重現的情況，算結果；不明原因掛掉就算失敗
- 喚醒失敗只允許是爆記憶體（wake_up 回 CUDA out of memory，job 92598 看到的情況）
- 有做的壓測，請求全部成功
用法：python3 experiments/mem-gap/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

CYCLES = 8

c = Check()
rounds = c.csv_rows("rounds.csv", expected=6)
rows = c.csv_rows("results.csv")
for r in rounds:
    name = f"{r['arm']} 第 {r['round']} 輪"
    mine = [x for x in rows if x["arm"] == r["arm"] and x["round"] == r["round"]]
    c.require(bool(mine), f"{name}：沒有任何 checkpoint，見 cycle.log")
    c.require(any(x["mib_large-0"] not in ("", None) for x in mine),
              f"{name}：沒有對到每個模型的用量（sampler 找不到模型的程式），無法算差額")
    c.require(any(x["torch_reserved_mib"] not in ("", None) for x in mine),
              f"{name}：沒有讀到 PyTorch 回報的用量（看 events.jsonl 的 torch 欄位）")
    if r["died"] == "True":
        c.require(r["oom_in_logs"] == "True",
                  f"{name}：第 {r['died_cycle']} 圈 {r['died_models']} 掛掉，但 server log 找不到爆記憶體，原因不明")
        continue  # 爆記憶體時壓測可能被打斷，不再要求請求全部成功
    c.require(r["finished"] == "True" and r["cycles_done"] == str(CYCLES),
              f"{name}：只跑完 {r['cycles_done']} 圈，應該跑完 {CYCLES} 圈（見 cycle.log）")
    # 喚醒時爆記憶體是想重現的情況，算結果；其他原因的喚醒失敗才算失敗
    c.require(r["wake_failed_other"] == "0",
              f"{name}：有 {r['wake_failed_other']} 次喚醒失敗、原因不是爆記憶體，見 events.jsonl")
    if r["arm"] == "stress":
        runs = int(r["stress_runs"])
        c.require(runs > 0, f"{name}：一次壓測都沒做（3B 每次都叫不醒？見 events.jsonl）")
        c.require(r["stress_failed"] == "0" and r["stress_completed"] == str(400 * runs),
                  f"{name}：壓測 {runs} 次，完成 {r['stress_completed']}、失敗 {r['stress_failed']}，應該完成 {400 * runs}")
c.finish()
