#!/usr/bin/env python3
"""畫 mem-gap 的圖（issue #172）。用法：python3 experiments/mem-gap/plot.py <結果資料夾> [輸出資料夾]

timeline.png：每輪一格，畫整張卡用量、所有程式加總、兩者的差額（GiB）隨時間的變化，
              底色標出壓測，直線標出喚醒（實線）與休眠（虛線），叉號標出模型掛掉的時間。
gap_by_cycle.png：「全部睡著」時整張卡的用量（上）與差額（下）對圈數，每輪一條線。越往右越高就代表沒還乾淨、越積越多。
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
    # 上：全部睡著時整張卡的用量（有沒有越積越多）；下：其中不屬於任何程式的差額
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for run in runs:
        arm, rnd = run.split(":")
        mine = [r for r in rows if r["arm"] == arm and r["round"] == rnd]
        xs = [int(r["cycle"]) for r in mine]
        style = dict(marker="o", color=COLORS[arm], alpha=0.5 + 0.15 * int(rnd), label=f"{arm} {rnd}")
        axes[0].plot(xs, [float(r["gpu_used_mib"]) / GIB for r in mine], **style)
        axes[1].plot(xs, [float(r["gap_mib"]) / GIB for r in mine], **style)
    axes[0].set_ylabel("whole GPU, all asleep (GiB)")
    axes[1].set_ylabel("gap, all asleep (GiB)")
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("cycle (0 = just launched, all asleep)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "gap_by_cycle.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
