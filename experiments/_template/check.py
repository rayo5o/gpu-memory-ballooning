#!/usr/bin/env python3
"""把跑實驗 issue 的「怎麼判斷跑成功」寫成程式。GPU4 跑完 job 會執行它，沒通過就把結果標成失敗，
任務 issue 也不能以「完成」關閉，要補跑成功才行。

用法：python3 experiments/<名稱>/check.py <結果資料夾>
複製範本後依自己的實驗改：要有幾份結果、每份要完成幾個請求、哪些情況算失敗。可用的檢查見 tools/result_checks.py。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
# 範本 run.sbatch 有四段壓測，每段送 400 個請求，全部都要成功
for name in ("burstA", "burstB", "bothA", "bothB"):
    c.bench_ok(f"{name}.json", expected=400)
c.finish()
