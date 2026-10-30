#!/usr/bin/env python3
"""從 results.csv 畫 fixed 與 kvcached 的延遲比較圖，存成最後一個結果資料夾裡的 ttft.png。

用法：python experiments/kvcached-overhead/plot.py results/<結果資料夾> [results/<補跑的結果資料夾> ...]
給多個資料夾時，各自的 results.csv 合在一起畫。
有請求失敗的那一輪（例如模型 OOM 中斷）不畫進折線，只在圖上註記。
"""
import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODES = {"fixed": ("fixed（各固定 45%）", "#eb6834", "s"), "fixed40": ("fixed（各固定 40%，補跑）", "#1baf7a", "^"),
         "kvcached": ("kvcached", "#2a78d6", "o")}
MODELS = {"small": "Qwen2.5-0.5B", "large": "Qwen2.5-1.5B"}

dirs = [Path(a) for a in sys.argv[1:]]
rows = [r for d in dirs for r in csv.DictReader(open(d / "results.csv", encoding="utf-8"))]
root = dirs[-1]
rates = sorted({int(r["rate"]) for r in rows})

plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans TC", "sans-serif"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, (model, title) in zip(axes, MODELS.items()):
    for mode, (label, color, marker) in MODES.items():
        xs, meds = [], []
        for i, rate in enumerate(rates):
            group = [r for r in rows if r["model"] == model and r["mode"] == mode and int(r["rate"]) == rate]
            ok = [float(r["mean_ttft_ms"]) for r in group if int(r["failed"]) == 0]
            bad = len(group) - len(ok)
            if not group:
                continue
            offset = {"fixed": -0.08, "fixed40": 0.0, "kvcached": 0.08}[mode]  # 只錯開點，線畫在正中間，避免看起來有差距
            ax.scatter([i + offset] * len(ok), ok, color=color, marker=marker, s=40, alpha=0.6,
                       edgecolor="white", linewidth=1, zorder=3)
            if ok:
                xs.append(i)
                meds.append(statistics.median(ok))
            if bad:
                ax.annotate(f"{mode}：{len(group)} 次中 {bad} 次\nOOM 中斷，只畫剩下的", (i + offset, min(ok) if ok else 1),
                            xytext=(0.72, 0.18), textcoords="axes fraction", fontsize=9, color="#555",
                            arrowprops={"arrowstyle": "-", "color": "#999", "lw": 0.8})
        if len(xs) > 1:
            ax.plot(xs, meds, color=color, lw=2, label=label, zorder=2)
        elif xs:  # 只有一個速率（補跑）時畫不出線，畫一條短橫線標中位數
            ax.plot([xs[0] - 0.15, xs[0] + 0.15], meds * 2, color=color, lw=2, label=label, zorder=2)
    ax.set_title(f"{title}（兩個模型同時被壓）", fontsize=11)
    ax.set_xticks(range(len(rates)), [str(r) for r in rates])
    ax.set_xlabel("每個模型每秒送進的請求數")
    ax.set_yscale("log")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("第一個字出現的平均時間 TTFT（毫秒，對數刻度）")
axes[1].legend(frameon=False, loc="upper left")
fig.suptitle("同一張 RTX 5090 放兩個模型：fixed 與 kvcached 的延遲（點是每一輪，線是中位數）", fontsize=12)
fig.tight_layout()
fig.savefig(root / "ttft.png", dpi=150)
print(f"已存 {root / 'ttft.png'}")
