#!/usr/bin/env python3
"""把每一輪的 mem.csv、torch.jsonl、release.jsonl、壓測結果整理成 results.csv。

記憶體（MiB）取時段中位數，避開單一取樣的雜訊：
  base：第一波壓測前 10 秒
  peak1：第一波壓測期間的最大值
  pre：閒置觸發前 10 秒（兩組都在閒置 30 秒時觸發，release 組還記憶體、control 組只記錄）
  post：觸發後第 10 到 30 秒
  end：最後 10 秒
每個時間點記 smi（nvidia-smi 總用量）、kvc（kvcached 已用 + 預先配置）、other（smi - kvc）。
torch_reserved / torch_allocated：PyTorch 在第一次觸發時回報的量（release 組取還之前的值），
torch_reserved_after：release 組還完之後的值。
延遲取 vllm bench serve 的 mean / p99 TTFT（第一個字出來的時間）和 mean TPOT（之後每個字的間隔），單位毫秒。
用法：python3 summarize.py <結果資料夾>
"""
import csv
import json
import statistics
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize_round(d: Path) -> dict | None:
    arm, rnd = d.name.rsplit("-", 1)
    phases = {name: float(t) for t, name in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
    if "end" not in phases:
        return None  # 這一輪沒跑完，check.py 會因為筆數不足擋下
    with open(d / "mem.csv", newline="") as fh:
        mem = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    for r in mem:
        r["smi"] = r["smi_mib"]
        r["kvc"] = r["kvc_used_mib"] + r["kvc_prealloc_mib"]
        r["other"] = r["smi_mib"] - r["kvc"]

    def window(lo, hi):
        return [r for r in mem if lo <= r["t"] < hi]

    events = read_jsonl(d / "release.jsonl")
    first = next((e for e in events if phases["idle_mid"] <= e["t"] < phases["burst2"]), None)
    row = {"arm": arm, "round": int(rnd), "triggers": len(events)}
    for b in ("burst1", "burst2"):
        bench = json.loads((d / f"{b}.json").read_text()) if (d / f"{b}.json").is_file() else {}
        row[f"{b}_completed"], row[f"{b}_failed"] = bench.get("completed"), bench.get("failed")
        for k in ("mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms"):
            row[f"{b}_{k}"] = round(bench[k], 1) if k in bench else None

    spans = {
        "base": window(phases["burst1"] - 10, phases["burst1"]),
        "peak1": window(phases["burst1"], phases["idle_mid"]),
        "pre": window(first["t"] - 10, first["t"]) if first else [],
        "post": window(first["t"] + 10, first["t"] + 30) if first else [],
        "end": window(phases["end"] - 10, phases["end"]),
    }
    for key in ("smi", "kvc", "other"):
        for name, rows in spans.items():
            agg = max if name == "peak1" else statistics.median
            row[f"{name}_{key}"] = round(agg(r[key] for r in rows)) if rows else None

    res = (first or {}).get("result", {}).get("results", [None])[0] if first else None
    stats = (res or {}).get("before", res) if isinstance(res, dict) else None
    row["torch_reserved"] = stats.get("reserved_mib") if stats else None
    row["torch_allocated"] = stats.get("allocated_mib") if stats else None
    after = (res or {}).get("after") if isinstance(res, dict) else None
    row["torch_reserved_after"] = after.get("reserved_mib") if after else None
    row["release_ms"] = (res or {}).get("release_ms") if isinstance(res, dict) else None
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
