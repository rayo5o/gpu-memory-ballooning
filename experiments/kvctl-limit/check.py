#!/usr/bin/env python3
"""kvctl-limit 的成功條件：2 設定 x 3 輪 = 6 筆，而且：
- 每輪都有在預定時間記錄上限（limit 組 `kvctl limit` 以 0 結束並回報已更新；control 組只記錄）
- 兩個模型的 kvcached 用量都有記到（調上限前後都有數字）
- 每個請求都有結果（A、B 的筆數等於流量檔的筆數）
- control 組（對照組）請求全部成功、兩個模型都沒有中途掛掉
limit 組有請求失敗或模型掛掉是要觀察的結果，不算失敗（記在 results.csv 和 died_*.txt）。
用法：python3 experiments/kvctl-limit/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
for r in c.csv_rows("results.csv", expected=6):
    name = f"{r['arm']} 第 {r['round']} 輪"
    if r["arm"] == "limit":
        c.require(r["limit_mode"] == "apply" and r["limit_rc"] == "0" and "Updated" in r["limit_output"],
                  f"{name}：kvctl limit 沒有成功（{r['limit_output'] or '沒有輸出'}，見 limit.log）")
    else:
        c.require(r["limit_mode"] == "dry-run" and r["limit_rc"] == "0", f"{name}：沒有記錄到上限（見 limit.log）")
    c.require(all(r[k] not in ("", None) for k in ("A_before", "B_before", "A_after", "B_after", "target")),
              f"{name}：kvcached 用量沒記齊（看 kvc.csv）")
    for who in ("A", "B"):
        c.require(r[f"{who}_n"] == r[f"{who}_expected"],
                  f"{name} {who}：只有 {r[f'{who}_n']} 個請求有結果，應該 {r[f'{who}_expected']} 個（看 replay.log）")
        if r["arm"] == "control":
            c.require(r[f"{who}_ok"] == r[f"{who}_expected"] and r[f"{who}_died"] == "0",
                      f"{name} {who}：成功 {r[f'{who}_ok']} 個、掛掉 {r[f'{who}_died']}，對照組應全部成功")
c.finish()
