#!/usr/bin/env python3
"""整理 skew-migrate 的結果（#176），寫出三份表到結果資料夾。

  results.csv     一列一次重播，欄位同 experiments/oversub-migrate/summarize.py（含 rejected、rejected_ratio、migrations）
  migrations.csv  一列一次搬卡：哪一段重播、重播開始後第幾秒、哪個模型、從哪張卡搬到哪張卡，
                  以及這個模型在同一段重播裡，搬卡前、搬卡後（到它下一次搬卡或這段結束）到達的請求數與 2 秒內回應的比例
  per_model.csv   一列一次重播的一個模型：請求數、2 秒內回應的比例、被拒絕的數量。
                  large-1 通常一開始搬去冷卡就不回來，所以「搬完之後有沒有變好」要比 migrate 和 paper 同一個模型的這一欄
重播開始的時間用 phases.txt（重播程式啟動前寫下），跟實際送出第一個請求差不到一秒，搬卡時間只是估計。
用法：python3 experiments/skew-migrate/summarize.py <結果資料夾>
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

# 跟本檔同名，用路徑載入才不會載到自己
_spec = importlib.util.spec_from_file_location(
    "migrate_summarize", Path(__file__).resolve().parents[1] / "oversub-migrate" / "summarize.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
FIELDS, EXTRA, summarize, phase_windows = _base.FIELDS, _base.EXTRA, _base.summarize, _base.phase_windows

MIG_FIELDS = ["mode", "round", "speedup", "t_s", "model", "from_gpu", "to_gpu", "in_flight",
              "before_total", "before_attainment", "after_total", "after_attainment"]
MODEL_FIELDS = ["mode", "round", "speedup", "model", "total", "ttft_slo_attainment", "rejected"]


def _attainment(reqs: list[dict]) -> float | None:
    return sum(1 for x in reqs if x.get("ttft_met")) / len(reqs) if reqs else None


def _requests(run_dir: Path, scale: float) -> list[dict]:
    scale_dir = next(p for p in run_dir.glob("scale-*") if abs(float(p.name.removeprefix("scale-")) - scale) < 1e-9)
    return [json.loads(line) for line in (scale_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _migrate_events(run_dir: Path) -> list[dict]:
    path = run_dir / "router" / "events.jsonl"
    if not path.is_file():
        return []
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next((e["epoch"] for e in events if e["event"] == "start"), None)
    if start is None:
        return []
    return [dict(e, epoch=start + e["t"]) for e in events if e["event"] == "migrate"]


def details(result_dir: Path, found: list[dict]) -> tuple[list[dict], list[dict]]:
    """回傳 (migrations.csv 的列, per_model.csv 的列)。found 是 summarize() 的結果。"""
    migs, per_model = [], []
    for r in found:
        run_dir = result_dir / f"{r['mode']}-{r['round']}"
        scale = 1 / r["speedup"]
        reqs = _requests(run_dir, scale)
        key = {"mode": r["mode"], "round": r["round"], "speedup": r["speedup"]}
        for model in sorted({x["model"] for x in reqs}):
            mine = [x for x in reqs if x["model"] == model]
            per_model.append(dict(key, model=model, total=len(mine), ttft_slo_attainment=_attainment(mine),
                                  rejected=sum(1 for x in mine if x.get("http_status") == 503)))
        start, end = phase_windows(run_dir).get(scale, (0, 0))
        events = [e for e in _migrate_events(run_dir) if start <= e["epoch"] < end]
        for i, e in enumerate(events):
            t = e["epoch"] - start
            nxt = next((n["epoch"] - start for n in events[i + 1:] if n["model"] == e["model"]), float("inf"))
            mine = [x for x in reqs if x["model"] == e["model"]]
            before = [x for x in mine if x["scheduled_s"] < t]
            after = [x for x in mine if t <= x["scheduled_s"] < nxt]
            migs.append(dict(key, t_s=round(t, 1), model=e["model"], from_gpu=e["from"], to_gpu=e["to"],
                             in_flight=e.get("requests", 0), before_total=len(before),
                             before_attainment=_attainment(before), after_total=len(after),
                             after_attainment=_attainment(after)))
    return migs, per_model


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    result_dir = Path(sys.argv[1])
    found = summarize(result_dir)
    migs, per_model = details(result_dir, found)
    _write(result_dir / "results.csv", FIELDS + EXTRA, found)
    _write(result_dir / "migrations.csv", MIG_FIELDS, migs)
    _write(result_dir / "per_model.csv", MODEL_FIELDS, per_model)
    print(f"寫出 results.csv {len(found)} 列、migrations.csv {len(migs)} 列、per_model.csv {len(per_model)} 列")


if __name__ == "__main__":
    main()
