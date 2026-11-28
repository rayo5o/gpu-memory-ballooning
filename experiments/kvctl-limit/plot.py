#!/usr/bin/env python3
"""畫 control 和 limit 兩組的記憶體曲線與延遲變化，存成結果資料夾裡的 memory.png。

上排：A、B 各自的 kvcached 用量（GB），橫軸是距離調上限幾秒（0 就是調上限的那一刻，control 組只記錄沒有調）。
下排：A、B 每 10 秒內送出的請求的 TTFT 中位數（秒），橫軸同上排。每條線是一輪，共 3 輪。
用法：python experiments/kvctl-limit/plot.py results/<結果資料夾>
"""
import csv
import json
import logging
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402

TITLES = {"control": "control（不調上限，對照組）", "limit": "limit（第 0 秒把 A 的上限壓到用量一半）"}
COLORS = {"A": "#2a78d6", "B": "#eb6834"}
GB = 1024

root = Path(sys.argv[1])
results = list(csv.DictReader(open(root / "results.csv", newline="", encoding="utf-8"))) \
    if (root / "results.csv").is_file() else []
plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "sans-serif"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey="row")
for col, (arm, title) in enumerate(TITLES.items()):
    mem_ax, lat_ax = axes[0][col], axes[1][col]
    for d in sorted(root.glob(f"{arm}-*")):
        if not (d / "phases.txt").is_file() or not (d / "kvc.csv").is_file():
            continue
        ph = {n: float(t) for t, n in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
        lim = [json.loads(x) for x in (d / "limit.jsonl").read_text().splitlines()] if (d / "limit.jsonl").is_file() else []
        t0 = lim[0]["t"] if lim else ph.get("limit")
        if t0 is None:
            continue
        rows = list(csv.DictReader(open(d / "kvc.csv", newline="")))
        ts = [float(r["t"]) - t0 for r in rows]
        for who in ("A", "B"):
            mem_ax.plot(ts, [float(r[f"kvc_{who}_mib"]) / GB for r in rows], color=COLORS[who], lw=1.3, alpha=0.6)
        if lim and "target" in lim[0] and arm == "limit":
            mem_ax.hlines(lim[0]["target"] / 2**30, 0, max(ts), color=COLORS["A"], lw=1, ls=":")
        reqs = d / "replay" / "requests.jsonl"
        bins = defaultdict(lambda: defaultdict(list))
        for line in (reqs.read_text().splitlines() if reqs.is_file() else []):
            r = json.loads(line)
            if r["status"] == "ok" and r["sent_s"] is not None and r["ttft_s"] is not None:
                b = (r["sent_s"] + ph["load"] - t0) // 10 * 10 + 5
                bins[r["model"]][b].append(r["ttft_s"])
        for who in ("A", "B"):
            xs = sorted(bins[who])
            lat_ax.plot(xs, [statistics.median(bins[who][x]) for x in xs], color=COLORS[who], lw=1.3, alpha=0.6)
    sel = [r for r in results if r["arm"] == arm]
    shrink = "、".join(r["A_shrink_s"] or "沒降到" for r in sel) if arm == "limit" else "-"
    gain = "、".join(f"{float(r['B_gain']) / GB:+.1f}" if r["B_gain"] else "-" for r in sel)
    mem_ax.set_title(f"{title}\nA 降到新上限花的秒數：{shrink}；B 多借到（GB）：{gain}", fontsize=10.5, loc="left")
    for ax in (mem_ax, lat_ax):
        ax.axvline(0, color="#7a7974", lw=1, ls="--")
        ax.grid(axis="y", color="#e3e1db", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    lat_ax.set_xlabel("距離調上限的秒數（虛線是調上限的那一刻）")
axes[0][0].set_ylabel("kvcached 用量（GB）")
axes[1][0].set_ylabel("TTFT 中位數（秒，每 10 秒一點）")
for who in ("A", "B"):
    axes[0][1].plot([], [], color=COLORS[who], lw=2, label=f"模型 {who}")
axes[0][1].plot([], [], color=COLORS["A"], lw=1, ls=":", label="A 的新上限")
axes[0][1].legend(frameon=False, loc="center right", fontsize=9)
fig.suptitle("同一張卡上兩個 Qwen2.5-1.5B 同時有負載：用 kvctl limit 壓低 A 的上限（每條線是一輪，共 3 輪）", fontsize=12)
fig.tight_layout()
fig.savefig(root / "memory.png", dpi=150)
print(f"已存 {root / 'memory.png'}")
