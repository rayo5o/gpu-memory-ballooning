#!/usr/bin/env python3
"""把每一輪的 kvc.csv、limit.jsonl、replay/requests.jsonl 整理成 results.csv。

時間都以「調上限的那一刻」為準（control 組是只記錄、沒有真的調的那一刻），kvcached 用量單位 MiB：
  A_before、B_before：調上限前 10 秒的中位數；A_after、B_after：調上限後第 30 到 60 秒的中位數
  B_gain：B_after - B_before，B 多借到多少
  target：要壓到多少（A 當下用量的一半）；A_shrink_s：調上限後幾秒 A 第一次降到 target 以下，沒降到就空白
延遲取 replay 每個請求的紀錄，依送出時間分成調上限前（負載第 20 秒到調上限）和調上限後（調上限後 10 秒到負載結束）：
  {A,B}_{pre,post}_ttft_ms、..._tpot_ms：該時段成功請求的中位數（毫秒）
  {A,B}_n、{A,B}_ok：該模型送了幾個、成功幾個；{A,B}_died：模型有沒有中途掛掉
用法：python3 summarize.py <結果資料夾> <流量檔>（流量檔用來算每個模型應該有幾個請求）
"""
import csv
import json
import statistics
import sys
from pathlib import Path


def median(xs):
    return round(statistics.median(xs), 1) if xs else None


def summarize_round(d: Path, duration: float) -> dict | None:
    arm, rnd = d.name.rsplit("-", 1)
    phases = {name: float(t) for t, name in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
    if "end" not in phases or "limit" not in phases:
        return None  # 這一輪沒跑完，check.py 會因為筆數不足擋下
    load = phases["load"]
    limits = [json.loads(x) for x in (d / "limit.jsonl").read_text().splitlines()] if (d / "limit.jsonl").is_file() else []
    lim = limits[0] if limits else {}
    t_lim = lim.get("t", phases["limit"])

    kvc = []  # (t, A, B)
    if (d / "kvc.csv").is_file():
        for r in csv.DictReader(open(d / "kvc.csv", newline="")):
            kvc.append((float(r["t"]), float(r["kvc_A_mib"]), float(r["kvc_B_mib"])))

    def window(col, lo, hi):
        return median([row[col] for row in kvc if t_lim + lo <= row[0] < t_lim + hi])

    row = {"arm": arm, "round": int(rnd), "limit_mode": lim.get("mode"), "limit_rc": lim.get("rc"),
           "limit_output": (lim.get("output") or lim.get("error") or "")[:120]}
    row["A_before"], row["B_before"] = window(1, -10, 0), window(2, -10, 0)
    row["A_after"], row["B_after"] = window(1, 30, 60), window(2, 30, 60)
    row["B_gain"] = round(row["B_after"] - row["B_before"], 1) if None not in (row["B_after"], row["B_before"]) else None
    target = lim["target"] / 2**20 if "target" in lim else None
    row["target"] = round(target, 1) if target is not None else None
    hit = next((t for t, a, _ in kvc if t >= t_lim and target is not None and a <= target), None)
    row["A_shrink_s"] = round(hit - t_lim, 1) if hit is not None else None

    reqs = [json.loads(x) for x in (d / "replay" / "requests.jsonl").read_text().splitlines()] \
        if (d / "replay" / "requests.jsonl").is_file() else []
    lim_off = t_lim - load
    for who in ("A", "B"):
        mine = [r for r in reqs if r["model"] == who]
        ok = [r for r in mine if r["status"] == "ok"]
        row[f"{who}_n"], row[f"{who}_ok"] = len(mine), len(ok)
        for tag, lo, hi in (("pre", 20, lim_off), ("post", lim_off + 10, duration)):
            sel = [r for r in ok if r["sent_s"] is not None and lo <= r["sent_s"] < hi]
            row[f"{who}_{tag}_ttft_ms"] = median([r["ttft_s"] * 1000 for r in sel if r["ttft_s"] is not None])
            row[f"{who}_{tag}_tpot_ms"] = median([r["tpot_s"] * 1000 for r in sel if r["tpot_s"] is not None])
        row[f"{who}_died"] = int((d / f"died_{who}.txt").is_file())
    return row


def main() -> None:
    root = Path(sys.argv[1])
    trace = [json.loads(x) for x in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if x.strip()]
    expected = {m: sum(r["model"] == m for r in trace) for m in ("A", "B")}
    duration = max((r["arrival_s"] for r in trace), default=0.0)
    rows = [r for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "phases.txt").is_file())
            if (r := summarize_round(d, duration))]
    for r in rows:
        r["A_expected"], r["B_expected"] = expected["A"], expected["B"]
    rows.sort(key=lambda r: (r["arm"], r["round"]))
    fields = list(rows[0]) if rows else ["arm", "round"]
    with open(root / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"results.csv：{len(rows)} 筆（預期 2 設定 x 3 輪 = 6 筆）")


if __name__ == "__main__":
    main()
