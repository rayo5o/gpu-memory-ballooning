#!/usr/bin/env python3
"""整理 mem-gap 的結果（issue #172）。用法：python3 experiments/mem-gap/summarize.py <結果資料夾>

差額（gap）= 整張卡用量 − 所有程式加總，單位 MiB。每個 checkpoint 取它之前 3 秒內記錄的中位數。

results.csv：每個 checkpoint 一列（組、輪、第幾圈、checkpoint 名稱、整張卡、程式加總、差額、kvcached 已用、
             PyTorch 留著與在用的量、每個模型的用量）。
rounds.csv： 每輪一列：完成幾圈、有沒有模型掛掉（是不是爆記憶體）、開模型前的差額、全部睡著時第 0 圈與最後一圈的差額、
             差額每圈平均增加多少（「全部睡著」時的差額對圈數的迴歸斜率）、整輪最大差額、壓測請求完成與失敗數。
"""
import csv
import json
import statistics
import sys
from pathlib import Path

MODELS = ["large-0", "small-0", "large-1", "small-1"]
OOM_MARKERS = ("out of memory", "OutOfMemoryError", "CUDA_ERROR_OUT_OF_MEMORY")


def num(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_mem(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as fh:
        rows = []
        for r in csv.DictReader(fh):
            row = {k: num(v) for k, v in r.items()}
            if row["gpu_used_mib"] is not None and row["apps_mib"] is not None:
                row["gap_mib"] = row["gpu_used_mib"] - row["apps_mib"]
                rows.append(row)
        return rows


def read_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def window(mem: list[dict], t: float, before: float = 3.0) -> list[dict]:
    return [r for r in mem if t - before <= r["t"] <= t]


def median(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.median(vals), 1) if vals else None


def slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, 1) if den else None


def torch_total(torch: dict, key: str) -> float | None:
    vals = [v.get(key) for v in torch.values() if isinstance(v, dict) and v.get(key) is not None]
    return round(sum(vals), 1) if vals else None


def oom_in_logs(run: Path) -> bool:
    for log in run.glob("server_*.log"):
        text = log.read_text(encoding="utf-8", errors="replace")
        if any(m in text for m in OOM_MARKERS):
            return True
    return False


def summarize_round(run: Path, arm: str, rnd: int) -> tuple[list[dict], dict]:
    mem = read_mem(run / "mem.csv")
    events = read_events(run / "events.jsonl")
    rows = []
    for e in events:
        if e["event"] != "checkpoint":
            continue
        w = window(mem, e["t"])
        torch = e.get("torch", {})
        row = {"arm": arm, "round": rnd, "cycle": e["cycle"], "checkpoint": e["name"], "t": e["t"],
               "small_ok": e.get("small_ok", ""), "large_ok": e.get("large_ok", ""),
               "gpu_used_mib": median(w, "gpu_used_mib"), "apps_mib": median(w, "apps_mib"),
               "gap_mib": median(w, "gap_mib"), "unmatched_mib": median(w, "unmatched_mib"),
               "kvc_used_mib": median(w, "kvc_used_mib"), "kvc_prealloc_mib": median(w, "kvc_prealloc_mib"),
               "torch_reserved_mib": torch_total(torch, "reserved_mib"),
               "torch_allocated_mib": torch_total(torch, "allocated_mib")}
        for m in MODELS:
            row[f"mib_{m}"] = median(w, f"mib_{m}")
            info = torch.get(m, {})
            row[f"torch_reserved_{m}"] = info.get("reserved_mib") if isinstance(info, dict) else None
        rows.append(row)

    asleep = [(r["cycle"], r["gap_mib"]) for r in rows if r["checkpoint"] == "asleep" and r["gap_mib"] is not None]
    died = [e for e in events if e["event"] == "died"]
    model_start = min((e["t"] for e in events), default=None)
    # 開模型前：記錄開始到第一個程式出現之前（apps_mib 是 0 的時候）
    before = [r for r in mem if r["apps_mib"] == 0 and (model_start is None or r["t"] < model_start)]
    bench_done = bench_failed = 0
    for b in sorted(run.glob("bench-c*.json")):
        d = json.loads(b.read_text(encoding="utf-8"))
        bench_done += d.get("completed", 0)
        bench_failed += d.get("failed", 0)
    wakes = [e for e in events if e["event"] == "wake"]
    summary = {
        "arm": arm, "round": rnd,
        "cycles_done": max((r["cycle"] for r in rows if r["checkpoint"] == "asleep"), default=-1),
        "finished": any(e["event"] == "done" for e in events),
        "died": bool(died), "died_cycle": died[0]["cycle"] if died else "",
        "died_models": "+".join(died[0]["models"]) if died else "",
        "oom_in_logs": oom_in_logs(run),
        "wake_failed_oom": sum(not e["ok"] and "out of memory" in e.get("error", "") for e in wakes),
        "wake_failed_other": sum(not e["ok"] and "out of memory" not in e.get("error", "") for e in wakes),
        "stress_runs": sum(e["event"] == "stress_end" for e in events),
        "gap_before_launch_mib": median(before, "gap_mib"),
        "gap_asleep_first_mib": asleep[0][1] if asleep else None,
        "gap_asleep_last_mib": asleep[-1][1] if asleep else None,
        "gap_asleep_slope_mib_per_cycle": slope([float(c) for c, _ in asleep], [g for _, g in asleep]),
        "gap_peak_mib": max((r["gap_mib"] for r in mem), default=None),
        "gpu_peak_mib": max((r["gpu_used_mib"] for r in mem), default=None),
        "stress_completed": bench_done, "stress_failed": bench_failed,
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    root = Path(sys.argv[1])
    runs = (root / "runs.txt").read_text(encoding="utf-8").split()
    all_rows, summaries = [], []
    for run in runs:
        arm, rnd = run.split(":")
        rows, summary = summarize_round(root / f"{arm}-{rnd}", arm, int(rnd))
        all_rows += rows
        summaries.append(summary)
    write_csv(root / "results.csv", all_rows)
    write_csv(root / "rounds.csv", summaries)
    for s in summaries:
        print(f"{s['arm']} 第 {s['round']} 輪：完成 {s['cycles_done']} 圈，"
              f"全部睡著時差額 {s['gap_asleep_first_mib']} → {s['gap_asleep_last_mib']} MiB"
              f"（每圈 {s['gap_asleep_slope_mib_per_cycle']}），最大差額 {s['gap_peak_mib']}，"
              f"喚醒時爆記憶體 {s['wake_failed_oom']} 次，{'有模型掛掉' if s['died'] else '沒有模型掛掉'}")


if __name__ == "__main__":
    main()
