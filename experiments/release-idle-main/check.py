#!/usr/bin/env python3
"""release-idle-main 的成功條件：跟 release-idle 相同（2 設定 x 3 輪 = 6 筆，每輪兩波各 400 個請求全部完成、
模型沒有中途掛掉，有讀到 kvcached 和 PyTorch 自己回報的用量，release 組還記憶體成功、control 組沒有還），
另外確認載入的真的是 kvcached main，不是共用 venv 裡的 0.1.6，而且每輪的 vLLM 都有掛上 kvcached。
這些只判斷「這次有沒有跑成功」，main 上的發現成不成立寫在 summary.md，不在這裡擋。
用法：python3 experiments/release-idle-main/check.py <結果資料夾>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

COMMIT = "6e6fd07dc11f439b867d9715d85c02e50db80250"  # 要跟 run.sbatch 的 KVC_COMMIT 一致

c = Check()
info = c.dir / "kvcached.txt"
text = info.read_text(encoding="utf-8") if info.exists() else ""
c.require(f"/work/ray/kvc-main/{COMMIT}/kvcached/" in text,
          f"kvcached.txt 顯示載入的不是 kvcached main {COMMIT[:7]}：{text.strip() or '檔案不存在'}")
for r in c.csv_rows("results.csv", expected=6):
    name = f"{r['arm']} 第 {r['round']} 輪"
    for b in ("burst1", "burst2"):
        c.require(r[f"{b}_failed"] == "0" and r[f"{b}_completed"] == "400",
                  f"{name} {b}：完成 {r[f'{b}_completed']}、失敗 {r[f'{b}_failed']}，應該完成 400")
    c.require(r["peak1_kvc"] not in ("", None) and float(r["peak1_kvc"]) > 0,
              f"{name}：沒讀到 kvcached 回報的用量，無法拆分記憶體（main 的共享記憶體格式可能變了）")
    c.require(r["torch_reserved"] not in ("", None),
              f"{name}：閒置時沒有讀到 PyTorch 回報的用量（看 release.jsonl 和 server.log）")
    if r["arm"] == "release":
        c.require(r["torch_reserved_after"] not in ("", None), f"{name}：release 沒有成功回傳還完之後的用量")
    else:
        c.require(r["torch_reserved_after"] in ("", None), f"{name}：對照組不該還記憶體")
    log = c.dir / f"{r['arm']}-{r['round']}" / "server.log"
    c.require(log.exists() and "[kvcached]" in log.read_text(encoding="utf-8", errors="replace"),
              f"{name}：server.log 沒有 kvcached 的紀錄，vLLM 可能沒掛上 kvcached")
for died in sorted(c.dir.glob("*/died.txt")):
    c.require(False, died.read_text(encoding="utf-8").strip())
c.finish()
