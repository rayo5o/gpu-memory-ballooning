#!/usr/bin/env python3
"""release-idle 的成功條件：2 設定 x 3 輪 = 6 筆，每輪兩波各 400 個請求全部完成、模型沒有中途掛掉，
有讀到 kvcached 和 PyTorch 自己回報的用量（缺一個就無法把總用量拆開），
而且閒置時真的觸發了：release 組還記憶體成功，control 組只記錄、沒有還。
用法：python3 experiments/release-idle/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
for r in c.csv_rows("results.csv", expected=6):
    name = f"{r['arm']} 第 {r['round']} 輪"
    for b in ("burst1", "burst2"):
        c.require(r[f"{b}_failed"] == "0" and r[f"{b}_completed"] == "400",
                  f"{name} {b}：完成 {r[f'{b}_completed']}、失敗 {r[f'{b}_failed']}，應該完成 400")
    c.require(r["peak1_kvc"] not in ("", None) and float(r["peak1_kvc"]) > 0,
              f"{name}：沒讀到 kvcached 回報的用量，無法拆分記憶體")
    c.require(r["torch_reserved"] not in ("", None),
              f"{name}：閒置時沒有讀到 PyTorch 回報的用量（看 release.jsonl 和 server.log）")
    if r["arm"] == "release":
        c.require(r["torch_reserved_after"] not in ("", None), f"{name}：release 沒有成功回傳還完之後的用量")
    else:
        c.require(r["torch_reserved_after"] in ("", None), f"{name}：對照組不該還記憶體")
for died in sorted(c.dir.glob("*/died.txt")):
    c.require(False, died.read_text(encoding="utf-8").strip())
c.finish()
