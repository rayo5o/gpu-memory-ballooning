#!/usr/bin/env python3
"""kvctl-limit-drop 的成功條件和 kvctl-limit 完全一樣（流程相同，只換流量），直接沿用那支 check.py。
用法：python3 experiments/kvctl-limit-drop/check.py <結果資料夾>
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "kvctl-limit" / "check.py"), run_name="__main__")
