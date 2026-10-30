#!/usr/bin/env python3
"""實驗的 check.py 共用的檢查工具。GPU4 跑完 job 後執行 check.py，沒通過就把結果標成失敗。

check.py 的寫法（見 experiments/_template/check.py）：
  c = Check()                       # 從命令列讀結果資料夾
  rows = c.csv_rows("results.csv", expected=48)
  c.require(條件, "不符合時要印的說明")
  c.finish()                        # 印出結果，有任何一項不符就以 1 結束
"""
import csv
import json
import sys
from pathlib import Path


class Check:
    def __init__(self, result_dir: str | None = None):
        sys.stdout.reconfigure(encoding="utf-8")
        if result_dir is None:
            if len(sys.argv) != 2:
                sys.exit("用法：python3 experiments/<名稱>/check.py <結果資料夾>")
            result_dir = sys.argv[1]
        self.dir = Path(result_dir)
        self.problems: list[str] = []
        if not self.dir.is_dir():
            self.problems.append(f"找不到結果資料夾 {self.dir}")

    def require(self, ok: bool, problem: str) -> bool:
        if not ok:
            self.problems.append(problem)
        return ok

    def csv_rows(self, name: str, expected: int | None = None) -> list[dict]:
        """讀結果資料夾裡的 csv。expected 是應該有幾筆，筆數不對就記為不符。"""
        path = self.dir / name
        if not self.require(path.is_file(), f"缺少 {name}"):
            return []
        with open(path, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if expected is not None:
            self.require(len(rows) == expected, f"{name} 有 {len(rows)} 筆，應該要 {expected} 筆")
        return rows

    def bench_ok(self, name: str, expected: int) -> dict:
        """檢查一份 vllm bench serve 的結果 json：請求全部完成、沒有失敗。

        vllm bench serve 有請求失敗時照樣以 0 結束，所以 job 狀態是 COMPLETED 不代表請求都成功。
        """
        path = self.dir / name
        if not self.require(path.is_file(), f"缺少 {name}"):
            return {}
        d = json.loads(path.read_text(encoding="utf-8"))
        self.require(d.get("failed", 0) == 0 and d.get("completed") == expected,
                     f"{name}：完成 {d.get('completed')} 個、失敗 {d.get('failed')} 個，應該完成 {expected} 個")
        return d

    def launch_logs_ok(self, pattern: str = "*/launch.log") -> None:
        """launch/launch.py 有模型啟動失敗或中途掛掉時，最後一行是「錯誤：...」。"""
        logs = sorted(self.dir.glob(pattern))
        self.require(bool(logs), f"找不到 {pattern}")
        for log in logs:
            lines = [x for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
            last = lines[-1] if lines else "（空檔）"
            self.require(not last.startswith("錯誤"), f"{log.relative_to(self.dir).as_posix()}：{last}")

    def finish(self) -> None:
        for p in self.problems:
            print(f"不符：{p}")
        if self.problems:
            print(f"未通過：{len(self.problems)} 項不符")
            sys.exit(1)
        print("通過")
        sys.exit(0)
