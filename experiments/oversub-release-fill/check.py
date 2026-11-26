#!/usr/bin/env python3
"""跟 experiments/oversub-release/check.py 相同的成功條件，只檢查 runs.txt 列的 3 輪（3 輪 × 4 種倍速 = 12 次重播）。
用法：python3 experiments/oversub-release-fill/check.py <結果資料夾>
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "oversub-release" / "check.py"), run_name="__main__")
