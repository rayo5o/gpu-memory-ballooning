#!/usr/bin/env python3
"""畫 control 和 release 中 A、B 各自的記憶體曲線，存成結果資料夾裡的 memory.png。

每個設定一格，橫軸是壓 A 開始後經過的秒數，縱軸是 GB。藍線是 A，橘線是 B，黑線是兩者合計。
三輪各畫一條線；灰底是壓測期間（先 A 後 B），虛線是 A 閒置 30 秒的觸發點。標題附上 B 的平均 TTFT 和失敗數。
用法：python experiments/release-share/plot.py results/<結果資料夾>
"""
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import engine_pid  # noqa: E402

TITLES = {"control": "control（A 不還，對照組）", "release": "release（A 閒置 30 秒自動還）"}
A_COLOR, B_COLOR, TOTAL = "#2a78d6", "#eb6834", "#0b0b0b"
GB = 1024

root = Path(sys.argv[1])
results = list(csv.DictReader(open(root / "results.csv", newline=""))) if (root / "results.csv").is_file() else []
plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "sans-serif"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (arm, title) in zip(axes, TITLES.items()):
    for d in sorted(root.glob(f"{arm}-*")):
        if not (d / "mem.csv").is_file() or not (d / "phases.txt").is_file():
            continue
        ph = {n: float(t) for t, n in (line.split() for line in (d / "phases.txt").read_text().splitlines())}
        t0 = ph["burstA"]
        series = defaultdict(dict)
        for line in (d / "mem.csv").read_text().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 3 and parts[2].isdigit():
                series[parts[1]][round(float(parts[0]) - t0, 1)] = float(parts[2]) / GB
        a, b = series.get(engine_pid(d / "server_A.log"), {}), series.get(engine_pid(d / "server_B.log"), {})
        ts = sorted(set(a) | set(b))
        ax.plot(ts, [a.get(t, 0) + b.get(t, 0) for t in ts], color=TOTAL, lw=1.5, alpha=0.5)
        ax.plot(sorted(a), [a[t] for t in sorted(a)], color=A_COLOR, lw=1.5, alpha=0.6)
        ax.plot(sorted(b), [b[t] for t in sorted(b)], color=B_COLOR, lw=1.5, alpha=0.6)
        for s, e in (("burstA", "idle2"), ("burstB", "idle3")):
            ax.axvspan(ph[s] - t0, ph[e] - t0, color="#efede7", lw=0, zorder=0)
        rel = d / "release.jsonl"
        for line in (rel.read_text().splitlines() if rel.is_file() else []):
            ax.axvline(json.loads(line)["t"] - t0, color="#7a7974", lw=1, ls="--")
    rows = [r for r in results if r["arm"] == arm]
    ttft = "、".join(f"{float(r['B_mean_ttft_ms']):,.0f}" if r["B_mean_ttft_ms"] else "-" for r in rows)
    failed = "、".join(r["B_failed"] or "-" for r in rows)
    died = sum(r["B_died"] == "1" for r in rows)
    ax.set_title(f"{title}\nB 平均 TTFT（ms）：{ttft}；B 失敗請求：{failed}" + (f"；B 掛掉 {died} 輪" if died else ""),
                 fontsize=10.5, loc="left")
    ax.set_xlabel("壓 A 開始後經過的秒數（灰底是壓測，先 A 後 B；虛線是 A 閒置 30 秒的觸發點）")
    ax.axhline(31.8, color="#7a7974", lw=1, ls=":")
    ax.set_ylim(0, 34)
    ax.grid(axis="y", color="#e3e1db", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("GPU 記憶體（GB）")
axes[0].text(0, 32.2, "整張卡 31.8 GB", color="#52514e", fontsize=9)
for color, label in ((TOTAL, "A + B 合計"), (A_COLOR, "模型 A"), (B_COLOR, "模型 B")):
    axes[1].plot([], [], color=color, lw=2, label=label)
axes[1].legend(frameon=False, loc="upper left", fontsize=9)
fig.suptitle("同一張卡上兩個 Qwen2.5-1.5B：A 還出來的記憶體，B 借得到嗎（每條線是一輪，共 3 輪）", fontsize=12)
fig.tight_layout()
fig.savefig(root / "memory.png", dpi=150)
print(f"已存 {root / 'memory.png'}")
