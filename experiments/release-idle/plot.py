#!/usr/bin/env python3
"""畫 control 和 release 的記憶體曲線，存成結果資料夾裡的 memory.png。

每個設定一格，橫軸是第一波壓測開始後經過的秒數，縱軸是 GB。黑線是 nvidia-smi 總用量，藍線是 kvcached 拿的，
橘線是 kvcached 管不到的部分（總用量 - kvcached）。三輪各畫一條線；灰底是壓測期間，虛線是閒置觸發的時間點。
用法：python experiments/release-idle/plot.py results/<結果資料夾>
"""
import csv
import json
import sys
from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # GPU4 和筆電只有其中一種中文字型
import matplotlib.pyplot as plt  # noqa: E402

TITLES = {"control": "control（不還，對照組）", "release": "release（閒置 30 秒自動還）"}
TOTAL, KVC, OTHER = "#0b0b0b", "#2a78d6", "#eb6834"
GB = 1024

root = Path(sys.argv[1])
plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "sans-serif"]
# 資料夾名稱是 <設定>-<輪> 或 <設定>-r<強度>-<輪>；每種強度畫一列，control 在左、release 在右
rates = sorted({d.name.rsplit("-", 1)[0].partition("-r")[2] for d in root.iterdir() if d.is_dir()} - {""}, key=int) or [""]
fig, grid = plt.subplots(len(rates), 2, figsize=(13, 4.6 * len(rates)), sharey=True, squeeze=False)
for row, rate in zip(grid, rates):
    for ax, arm in zip(row, ("control", "release")):
        prefix = f"{arm}-r{rate}" if rate else arm
        for d in sorted(root.glob(f"{prefix}-*")):
            if d.name.rsplit("-", 1)[0] != prefix or not (d / "mem.csv").is_file() or not (d / "phases.txt").is_file():
                continue
            ph = {n: float(t) for t, n in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(d / "mem.csv", newline=""))]
            t0 = ph["burst1"]
            t = [r["t"] - t0 for r in rows]
            kvc = [(r["kvc_used_mib"] + r["kvc_prealloc_mib"]) / GB for r in rows]
            total = [r["smi_mib"] / GB for r in rows]
            ax.plot(t, total, color=TOTAL, lw=1.5, alpha=0.55)
            ax.plot(t, [a - b for a, b in zip(total, kvc)], color=OTHER, lw=1.5, alpha=0.55)
            ax.plot(t, kvc, color=KVC, lw=1.5, alpha=0.55)
            for a, b in (("burst1", "idle_mid"), ("burst2", "idle_after")):
                if a in ph and b in ph:
                    ax.axvspan(ph[a] - t0, ph[b] - t0, color="#efede7", lw=0, zorder=0)
            rel = d / "release.jsonl"
            for line in (rel.read_text().splitlines() if rel.is_file() else []):
                ax.axvline(json.loads(line)["t"] - t0, color="#7a7974", lw=1, ls="--")
        ax.set_title(TITLES[arm] + (f"，每秒 {rate} 個請求" if rate else ""), fontsize=11, loc="left")
        ax.set_xlabel("第一波壓測開始後經過的秒數（灰底是壓測，虛線是閒置 30 秒的觸發點）")
        ax.grid(axis="y", color="#e3e1db", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    row[0].set_ylabel("GPU 記憶體（GB）")
if rates == [""]:  # 原本每秒 40 個的實驗，標上實驗前的預測
    grid[0][1].axhline(9, color="#7a7974", lw=1, ls=":")
    grid[0][1].text(grid[0][1].get_xlim()[1], 9.2, "實驗前預測：還完降到 9 GB", ha="right", color="#52514e", fontsize=9)
for color, label in ((TOTAL, "nvidia-smi 總用量"), (OTHER, "kvcached 管不到的部分"), (KVC, "kvcached 拿的")):
    grid[0][0].plot([], [], color=color, lw=2, label=label)
grid[0][0].legend(frameon=False, loc="center right", fontsize=9)
fig.suptitle("Qwen2.5-1.5B：閒置時叫 PyTorch 把留著的記憶體還回去（每條線是一輪，共 3 輪）", fontsize=12)
fig.tight_layout()
fig.savefig(root / "memory.png", dpi=150)
print(f"已存 {root / 'memory.png'}")
