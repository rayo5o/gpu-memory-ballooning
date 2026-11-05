#!/usr/bin/env python3
"""把幾份 oversub-migrate 結果合在一起，寫出 combined.csv 和兩張圖，存在第一個結果資料夾。

同一個「設定、第幾輪」出現在多份結果時用前面那份，所以補跑的結果放第一個。只算 4 種倍速都跑完的輪次。
  attainment.png：橫軸播放速度，縱軸 2 秒內回應的比例，每種做法一條線（3 輪平均，直線段是最低到最高）
  reject_migrate.png：左邊是被拒絕的比例，右邊是搬卡次數，畫法相同
用法：python experiments/oversub-migrate/plot.py <補跑的結果資料夾> <其他結果資料夾>...
"""
import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import EXTRA, FIELDS, summarize  # noqa: E402

SPEEDS = (1, 2, 4, 8)
# 顏色照固定順序給，標記形狀也不同，色盲或黑白列印也分得出來
MODES = {
    "fixed": ("固定切分（對照組）", "#2a78d6", "s"),
    "naive": ("隨用隨借", "#eb6834", "o"),
    "paper": ("論文排程", "#1baf7a", "^"),
    "migrate_lo": ("論文排程 + 搬卡（門檻 0.003）", "#eda100", "D"),
    "migrate_hi": ("論文排程 + 搬卡（門檻 0.1）", "#e87ba4", "v"),
}
INK, MUTED, GRID = "#0b0b0b", "#7a7974", "#e6e4dd"


def combine(dirs: list[Path]) -> list[dict]:
    picked: dict[tuple[str, int], tuple[Path, list[dict]]] = {}
    for d in dirs:
        by_run = defaultdict(list)
        for r in summarize(d):
            by_run[(r["mode"], int(r["round"]))].append(r)
        for key, rs in by_run.items():
            if key not in picked and sorted(int(r["speedup"]) for r in rs) == list(SPEEDS):
                picked[key] = (d, rs)
    out = []
    for (mode, rnd), (d, rs) in sorted(picked.items()):
        out += [dict(r, source=d.name) for r in sorted(rs, key=lambda r: int(r["speedup"]))]
    return out


def series(rows: list[dict], mode: str, field: str, scale: float = 1.0):
    mean, low, high = [], [], []
    for s in SPEEDS:
        vals = [float(r[field]) * scale for r in rows if r["mode"] == mode and int(r["speedup"]) == s]
        mean.append(sum(vals) / len(vals))
        low.append(min(vals))
        high.append(max(vals))
    return mean, low, high


def draw(ax, rows: list[dict], field: str, scale: float, modes) -> None:
    for i, mode in enumerate(modes):
        label, color, marker = MODES[mode]
        mean, low, high = series(rows, mode, field, scale)
        x = [s * (1 + (i - 2) * 0.03) for s in SPEEDS]  # 稍微錯開，重疊的點才看得到
        ax.vlines(x, low, high, color=color, lw=2)
        ax.plot(x, mean, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SPEEDS, [f"{s} 倍" for s in SPEEDS])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel("播放速度（流量檔的時間壓縮幾倍，越右請求越密）", color=INK)


def main() -> None:
    dirs = [Path(a) for a in sys.argv[1:]]
    rows = combine(dirs)
    out = dirs[0]
    with open(out / "combined.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + EXTRA + ["source"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    runs = defaultdict(set)
    for r in rows:
        runs[r["mode"]].add(int(r["round"]))
    print("每種做法用到的輪次：" + "；".join(f"{m} {sorted(runs[m])}" for m in MODES))

    plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "sans-serif"]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    draw(ax, rows, "ttft_slo_attainment", 100, MODES)
    ax.set_ylabel("2 秒內回應第一個字的比例（%）", color=INK)
    ax.set_title("4 張 RTX 5090、16 個模型：播放速度 vs 2 秒內回應的比例\n點是 3 輪平均，直線段是 3 輪的最低到最高",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "attainment.png", dpi=150)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    draw(left, rows, "rejected_ratio", 100, MODES)
    left.set_ylabel("被拒絕的比例（%，到達 10 秒還沒回第一個字）", color=INK)
    left.set_title("被拒絕的比例（固定切分沒經過拒絕，一直是 0）", loc="left", fontsize=11, color=INK)
    left.legend(frameon=False, fontsize=9, loc="upper left")
    draw(right, rows, "migrations", 1, ("migrate_lo", "migrate_hi"))
    right.set_ylabel("搬卡次數（每段重播）", color=INK)
    right.set_title("搬卡次數（只有兩種搬卡做法會搬）", loc="left", fontsize=11, color=INK)
    right.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "reject_migrate.png", dpi=150)
    print(f"寫出 {out / 'combined.csv'}、attainment.png、reject_migrate.png")


if __name__ == "__main__":
    main()
