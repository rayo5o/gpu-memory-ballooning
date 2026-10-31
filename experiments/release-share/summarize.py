#!/usr/bin/env python3
"""把每一輪的 mem.csv、release.jsonl、壓測結果整理成 results.csv。

每個模型的用量看 mem.csv 裡它的 EngineCore PID（從 server_A.log、server_B.log 的「EngineCore pid=」找），MiB：
  A_pre：觸發前 10 秒的中位數；A_post：觸發後第 10 到 30 秒的中位數（兩組都在 A 閒置 30 秒時觸發）
  A_before_B、B_before_B：壓 B 之前 10 秒的中位數
  B_peak：壓 B 開始到結束（含之後 30 秒）的最大值；total_peak_B：同時段兩個模型合計的最大值
B 的延遲取 vllm bench serve 的 mean / p99 TTFT 和 mean TPOT（毫秒）；B_died 是 B 有沒有中途掛掉。
用法：python3 summarize.py <結果資料夾>
"""
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def engine_pid(log: Path) -> str | None:
    m = re.search(r"EngineCore(?:_\d+)? pid=(\d+)", log.read_text(errors="replace")) if log.is_file() else None
    return m.group(1) if m else None


def summarize_round(d: Path) -> dict | None:
    arm, rnd = d.name.rsplit("-", 1)
    phases = {name: float(t) for t, name in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
    if "end" not in phases:
        return None  # 這一輪沒跑完，check.py 會因為筆數不足擋下
    series = defaultdict(list)  # PID -> [(t, MiB)]
    for line in (d / "mem.csv").read_text().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[2].isdigit():
            series[parts[1]].append((float(parts[0]), float(parts[2])))
    pid = {"A": engine_pid(d / "server_A.log"), "B": engine_pid(d / "server_B.log")}

    def median(who, lo, hi):
        vs = [v for t, v in series.get(pid[who], []) if lo <= t < hi]
        return round(statistics.median(vs)) if vs else None

    events = [json.loads(x) for x in (d / "release.jsonl").read_text().splitlines()] if (d / "release.jsonl").is_file() else []
    first = next((e for e in events if phases["idle2"] <= e["t"] < phases["burstB"]), None)
    row = {"arm": arm, "round": int(rnd), "triggered": int(first is not None)}
    if first:
        row["A_pre"] = median("A", first["t"] - 10, first["t"])
        row["A_post"] = median("A", first["t"] + 10, first["t"] + 30)
    else:
        row["A_pre"] = row["A_post"] = None
    row["A_before_B"] = median("A", phases["burstB"] - 10, phases["burstB"])
    row["B_before_B"] = median("B", phases["burstB"] - 10, phases["burstB"])
    lo, hi = phases["burstB"], phases["end"]
    b_vals = [v for t, v in series.get(pid["B"], []) if lo <= t < hi]
    row["B_peak"] = round(max(b_vals)) if b_vals else None
    totals = defaultdict(float)
    for p in pid.values():
        for t, v in series.get(p, []):
            if lo <= t < hi:
                totals[round(t, 1)] += v
    row["total_peak_B"] = round(max(totals.values())) if totals else None

    res = first["result"].get("results", [None])[0] if first else None
    row["A_torch_reserved_after"] = res.get("after", {}).get("reserved_mib") if isinstance(res, dict) else None
    for who in ("A", "B"):
        f = d / f"burst{who}.json"
        bench = json.loads(f.read_text()) if f.is_file() else {}
        row[f"{who}_completed"], row[f"{who}_failed"] = bench.get("completed"), bench.get("failed")
    bench_b = json.loads((d / "burstB.json").read_text()) if (d / "burstB.json").is_file() else {}
    for k in ("mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms"):
        row[f"B_{k}"] = round(bench_b[k], 1) if k in bench_b else None
    row["B_died"] = int((d / "died_B.txt").is_file())
    return row


def main() -> None:
    root = Path(sys.argv[1])
    rows = [r for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "phases.txt").is_file())
            if (r := summarize_round(d))]
    rows.sort(key=lambda r: (r["arm"], r["round"]))
    fields = list(rows[0]) if rows else ["arm", "round"]
    with open(root / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"results.csv：{len(rows)} 筆（預期 2 設定 x 3 輪 = 6 筆）")


if __name__ == "__main__":
    main()
