#!/usr/bin/env python3
"""畫 mem-gap 的圖（issue #172）。用法：python3 experiments/mem-gap/plot.py <結果資料夾> [輸出資料夾]

timeline.png：每輪一格，畫整張卡用量、所有程式加總、兩者的差額（GiB）隨時間的變化，
              底色標出壓測，直線標出喚醒（實線）與休眠（虛線），叉號標出模型掛掉的時間。
gap_by_cycle.png：「全部睡著」時的差額對圈數，每輪一條線。越往右越高就代表休眠沒還乾淨、越積越多。
需要先跑 summarize.py。
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import read_events, read_mem  # noqa: E402

GIB = 1024
COLORS = {"stress": "#c2410c", "control": "#2563eb"}


def main() -> None:
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root
    out.mkdir(parents=True, exist_ok=True)
    runs = (root / "runs.txt").read_text(encoding="utf-8").split()

    fig, axes = plt.subplots(len(runs), 1, figsize=(12, 2.6 * len(runs)), sharey=True, squeeze=False)
    for ax, run in zip(axes[:, 0], runs):
        arm, rnd = run.split(":")
        d = root / f"{arm}-{rnd}"
        mem, events = read_mem(d / "mem.csv"), read_events(d / "events.jsonl")
        if not mem:
            ax.set_title(f"{arm} round {rnd}: no data")
            continue
        t0 = mem[0]["t"]
        ts = [(r["t"] - t0) for r in mem]
        ax.plot(ts, [r["gpu_used_mib"] / GIB for r in mem], color="#111827", lw=1.2, label="whole GPU")
        ax.plot(ts, [r["apps_mib"] / GIB for r in mem], color="#6b7280", lw=1.0, label="sum of processes")
        ax.plot(ts, [r["gap_mib"] / GIB for r in mem], color=COLORS[arm], lw=1.4, label="gap (GPU - processes)")
        start = None
        for e in events:
            x = e["t"] - t0
            if e["event"] == "stress_start":
                start = x
            elif e["event"] == "stress_end" and start is not None:
                ax.axvspan(start, x, color=COLORS["stress"], alpha=0.08, lw=0)
                start = None
            elif e["event"] in ("wake", "sleep"):
                ax.axvline(x, color="#9ca3af", lw=0.5, ls="-" if e["event"] == "wake" else ":")
            elif e["event"] == "died":
                ax.plot([x], [0], marker="x", color="#dc2626", ms=10, mew=2)
        ax.set_title(f"{arm} round {rnd}", loc="left", fontsize=10)
        ax.set_ylabel("GiB")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8, ncol=3)
    axes[-1, 0].set_xlabel("seconds since sampling started (solid line: wake, dotted: sleep, shaded: stress)")
    fig.tight_layout()
    fig.savefig(out / "timeline.png", dpi=130)
    plt.close(fig)

    with open(root / "results.csv", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["checkpoint"] == "asleep" and r["gap_mib"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for run in runs:
        arm, rnd = run.split(":")
        mine = [r for r in rows if r["arm"] == arm and r["round"] == rnd]
        ax.plot([int(r["cycle"]) for r in mine], [float(r["gap_mib"]) / GIB for r in mine], marker="o",
                color=COLORS[arm], alpha=0.5 + 0.15 * int(rnd), label=f"{arm} {rnd}")
    ax.set_xlabel("cycle (0 = just launched, all asleep)")
    ax.set_ylabel("gap while all models asleep (GiB)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "gap_by_cycle.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
