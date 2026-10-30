#!/usr/bin/env python3
"""畫三種設定的記憶體曲線，存成結果資料夾裡的 memory.png。

每個設定一格，橫軸是壓測開始後經過的秒數，縱軸是 GB。藍線是 kvcached 自己拿的，橘線是 kvcached 管不到的部分
（nvidia-smi 總用量減掉 kvcached），三輪各畫一條細線，灰底是壓測期間。
用法：python experiments/memory-release/plot.py results/<結果資料夾>
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = {"default": "default（預設，對照組）", "noprealloc": "noprealloc（關掉預先配置）", "nocache": "nocache（不保留快取區塊）"}
KVC, OTHER = "#2a78d6", "#eb6834"
GB = 1024

root = Path(sys.argv[1])
plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans TC", "sans-serif"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, (arm, title) in zip(axes, ARMS.items()):
    for d in sorted(root.glob(f"{arm}-*")):
        ph = {n: float(t) for t, n in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(d / "mem.csv", newline=""))]
        t = [r["t"] - ph["burst"] for r in rows]
        kvc = [(r["kvc_used_mib"] + r["kvc_prealloc_mib"]) / GB for r in rows]
        other = [r["smi_mib"] / GB - k for r, k in zip(rows, kvc)]
        ax.plot(t, other, color=OTHER, lw=2, alpha=0.6)
        ax.plot(t, kvc, color=KVC, lw=2, alpha=0.6)
        ax.axvspan(0, ph["idle_after"] - ph["burst"], color="#e5e5e5", lw=0, zorder=0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("壓測開始後經過的秒數（灰底是壓測期間）")
    ax.set_xlim(-30, 330)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("GPU 記憶體（GB）")
axes[0].text(120, 17.3, "kvcached 管不到的部分", color="#333", fontsize=10)
axes[0].text(120, 2.2, "kvcached 拿的", color="#333", fontsize=10)
axes[2].plot([], [], color=OTHER, lw=2, label="kvcached 管不到的部分（總用量 - kvcached）")
axes[2].plot([], [], color=KVC, lw=2, label="kvcached 拿的")
axes[2].legend(frameon=False, loc="center right", fontsize=9)
fig.suptitle("Qwen2.5-1.5B 壓測後閒置 5 分鐘：kvcached 幾秒內就還，其他部分完全不還（每條線是一輪，共 3 輪）", fontsize=12)
fig.tight_layout()
fig.savefig(root / "memory.png", dpi=150)
print(f"已存 {root / 'memory.png'}")
