#!/usr/bin/env python3
"""release-share 的成功條件：2 設定 x 3 輪 = 6 筆，每輪 A 的 400 個請求全部完成、A 沒有中途掛掉，
兩個模型的記憶體都有記到（找得到各自的 PID），A 在閒置時有觸發：release 組還成功、control 組沒還，
而且 B 的壓測有留下結果。B 出錯或當掉是要觀察的結果，不算失敗。
用法：python3 experiments/release-share/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
for r in c.csv_rows("results.csv", expected=6):
    name = f"{r['arm']} 第 {r['round']} 輪"
    c.require(r["A_failed"] == "0" and r["A_completed"] == "400",
              f"{name} A：完成 {r['A_completed']}、失敗 {r['A_failed']}，應該完成 400")
    c.require(r["A_pre"] not in ("", None) and r["B_before_B"] not in ("", None),
              f"{name}：沒記到 A 或 B 的記憶體（看 server_*.log 有沒有 EngineCore pid）")
    c.require(r["triggered"] == "1", f"{name}：A 閒置 30 秒時沒有觸發（看 release.jsonl）")
    if r["arm"] == "release":
        c.require(r["A_torch_reserved_after"] not in ("", None), f"{name}：A 沒有成功還記憶體")
    else:
        c.require(r["A_torch_reserved_after"] in ("", None), f"{name}：對照組 A 不該還記憶體")
    c.require(r["B_completed"] not in ("", None) or r["B_died"] == "1", f"{name}：B 的壓測沒有留下結果")
for died in sorted(c.dir.glob("*/died.txt")):
    c.require(False, died.read_text(encoding="utf-8").strip())
c.finish()
