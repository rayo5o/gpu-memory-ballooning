#!/usr/bin/env python3
"""scheduler-wire 的成功條件：4 張卡上的小模型都醒著並各回答一筆，4 個大模型都休眠，沒有被延後的請求。

用法：python3 experiments/scheduler-wire/check.py <結果資料夾>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from result_checks import Check  # noqa: E402

c = Check()
path = c.dir / "wire.json"
if c.require(path.is_file(), "缺少 wire.json"):
    data = json.loads(path.read_text(encoding="utf-8"))
    c.require(data.get("wake") == [f"small-{i}" for i in range(4)],
              f"wake 應為 small-0 到 small-3，實際是 {data.get('wake')}")
    c.require(data.get("sleep") == [f"large-{i}" for i in range(4)],
              f"sleep 應為 large-0 到 large-3，實際是 {data.get('sleep')}")
    c.require(data.get("deferred") == [], f"有請求被延後：{data.get('deferred')}")
    answers = data.get("answers") or []
    got = sorted((a.get("gpu"), a.get("model"), bool(str(a.get("text") or "").strip())) for a in answers)
    expect = [(i, f"small-{i}", True) for i in range(4)]
    c.require(got == expect, f"應有 4 張卡的小模型各一筆非空回覆，實際 {got}")
c.launch_logs_ok("launch.log")
c.finish()
