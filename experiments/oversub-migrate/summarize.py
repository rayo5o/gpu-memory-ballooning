#!/usr/bin/env python3
"""把每一輪、每種倍速的重播結果整理成 results.csv，一列一次重播。

欄位跟 main-baseline/summarize.py 相同，另外加：
  rejected、rejected_ratio：router 回 503（等太久還沒回第一個字）的請求數與比例，分母是流量檔的請求數
  migrations：這段重播期間 router 搬卡的次數（router/events.jsonl 的 migrate，依 phases.txt 的時間切段）
用法：python3 experiments/oversub-migrate/summarize.py <結果資料夾>
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

# 跟本檔同名，用路徑載入才不會載到自己
_spec = importlib.util.spec_from_file_location(
    "baseline_summarize", Path(__file__).resolve().parents[1] / "main-baseline" / "summarize.py")
_baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_baseline)
FIELDS, rows = _baseline.FIELDS, _baseline.rows

EXTRA = ["rejected", "rejected_ratio", "migrations"]


def phase_windows(run_dir: Path) -> dict[float, tuple[float, float]]:
    """phases.txt 每一行是「Unix 時間 scale<時間乘數>」或「Unix 時間 end」，回傳 時間乘數 → (開始, 結束)。"""
    marks = [line.split() for line in (run_dir / "phases.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = {}
    for (t, name), (t_next, _) in zip(marks, marks[1:]):
        out[float(name.removeprefix("scale"))] = (float(t), float(t_next))
    return out


def migration_times(run_dir: Path) -> list[float]:
    path = run_dir / "router" / "events.jsonl"
    if not path.is_file():
        return []
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next((e["epoch"] for e in events if e["event"] == "start"), None)
    if start is None:
        return []
    return [start + e["t"] for e in events if e["event"] == "migrate"]


def summarize(result_dir: Path) -> list[dict]:
    """回傳每次重播一列，欄位是 FIELDS + EXTRA。plot.py 也用它合併多份結果。"""
    found = rows(result_dir)
    for r in found:
        run_dir = result_dir / f"{r['mode']}-{r['round']}"
        scale = 1 / r["speedup"]
        scale_dir = next(p for p in run_dir.glob("scale-*") if abs(float(p.name.removeprefix("scale-")) - scale) < 1e-9)
        statuses = [json.loads(line).get("http_status") for line in
                    (scale_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        r["rejected"] = sum(1 for s in statuses if s == 503)
        r["rejected_ratio"] = r["rejected"] / r["total"] if r["total"] else None
        start, end = phase_windows(run_dir).get(scale, (0, 0))
        r["migrations"] = sum(1 for t in migration_times(run_dir) if start <= t < end)
    return found


def main() -> None:
    result_dir = Path(sys.argv[1])
    found = summarize(result_dir)
    with open(result_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + EXTRA)
        w.writeheader()
        w.writerows(found)
    print(f"寫出 {result_dir / 'results.csv'}，{len(found)} 列")


if __name__ == "__main__":
    main()
