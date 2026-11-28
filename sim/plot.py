"""畫模擬結果的圖。在 repo 根目錄執行（要先跑過 python3 -m sim calibrate 與 python3 -m sim scale）：

  pip install matplotlib
  python3 sim/plot.py

輸出 sim/out/calibrate/calibration.png、sim/out/scale/scale32.png 與 sim/out/oversub/oversub.png（要先跑 python3 -m sim oversub）。顏色、標籤跟 plots/ 的主實驗圖相同。
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "plots"))
from make_all import MAIN_MODES, TEXT_MUTED, plt, save  # noqa: E402

# (做法, 搬移門檻) → 顏色、標記、標籤。延伸做法接在主實驗四種之後，三種門檻依序用預設配色的第 5、6、7 色
SCALE_SERIES = {**{(mode, "0"): style for mode, style in MAIN_MODES.items()},
                ("paper-migrate", "0"): ("#e87ba4", "v", "論文的排程＋搬卡，搬移門檻 0（延伸）"),
                ("paper-migrate", "0.003"): ("#008300", "P", "論文的排程＋搬卡，搬移門檻 0.003（延伸）"),
                ("paper-migrate", "0.1"): ("#6250d6", "X", "論文的排程＋搬卡，搬移門檻 0.1（延伸）")}

REAL = [ROOT / "results" / "20261101-0038-main-baseline-94" / "results.csv",
        ROOT / "results" / "20261101-0201-main-router-96" / "results.csv"]


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def spread(values: list[float]) -> tuple[float, float, float]:
    """平均，以及平均到最小、最大的距離（畫誤差線用）。"""
    mean = sum(values) / len(values)
    return mean, mean - min(values), max(values) - mean


def plot_calibration() -> Path:
    """實線是 #16 真實結果，虛線空心是模擬；點是 3 輪平均，直線範圍是 3 輪的最小到最大。"""
    groups = {"真實（#16）": [r for p in REAL for r in read(p)],
              "模擬": read(HERE / "out" / "calibrate" / "results.csv")}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for source, rows in groups.items():
        by = defaultdict(list)
        for r in rows:
            by[(r["mode"], int(r["speedup"]))].append(float(r["ttft_slo_attainment"]) * 100)
        sim = source == "模擬"
        for mode, (color, marker, label) in MAIN_MODES.items():
            speeds = sorted(s for m, s in by if m == mode)
            stats = [spread(by[(mode, s)]) for s in speeds]
            ax.errorbar(speeds, [m for m, _, _ in stats], yerr=[[lo for _, lo, _ in stats], [hi for _, _, hi in stats]],
                        color=color, marker=marker, ms=7 if sim else 6, lw=1.5 if sim else 2, capsize=3,
                        ls="--" if sim else "-", mfc="white" if sim else color, label=f"{label}・{source}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
    ax.set_xlabel("流量播放速度（倍）")
    ax.set_ylim(80, 101)
    ax.set_ylabel("2 秒內出現第一個字的請求（%）")
    ax.set_title("4 卡校準：模擬對照真實（8 個模型擠在 2 張卡）", loc="left", fontsize=11)
    fixed16 = {source: "、".join(f"{float(r['ttft_slo_attainment']) * 100:.1f}%"
                                 for r in sorted(rows, key=lambda r: int(r["round"]))
                                 if r["mode"] == "fixed" and r["speedup"] == "16")
               for source, rows in groups.items()}
    ax.text(0.03, 0.05, "其他做法每次都 100%，線重疊\n固定切分 16 倍速的 3 輪：\n"
            + "\n".join(f"  {s} {v}" for s, v in fixed16.items()),
            transform=ax.transAxes, fontsize=8, color=TEXT_MUTED, va="bottom")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, HERE / "out" / "calibrate" / "calibration.png")


def plot_scale() -> Path:
    """左：64 個模型固定、卡數變多（論文圖 9a 的格式）。右：卡數、模型數、流量一起放大。點是 3 個種子平均，直線是最小到最大。"""
    rows = read(HERE / "out" / "scale" / "results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, scenario in zip(axes, ("sweep", "proportional")):
        by = defaultdict(list)
        for r in rows:
            if r["scenario"] == scenario:
                by[(r["mode"], r["migration_threshold"], int(r["gpus"]))].append(float(r["ttft_slo_attainment"]) * 100)
        gpus = sorted({g for _, _, g in by})
        for (mode, threshold), (color, marker, label) in SCALE_SERIES.items():
            if not by.get((mode, threshold, gpus[0])):
                continue  # MAIN_MODES 有模擬器沒做的做法（例如 naive），沒有資料就不畫
            stats = [spread(by[(mode, threshold, g)]) for g in gpus]
            ax.errorbar(gpus, [m for m, _, _ in stats], yerr=[[lo for _, lo, _ in stats], [hi for _, _, hi in stats]],
                        color=color, marker=marker, ms=6, lw=2, capsize=3, label=label)
        ax.set_xticks(gpus, [str(g) for g in gpus])
        ax.axhline(99, color=TEXT_MUTED, lw=1, ls="--")
        ax.text(gpus[0], 99, " 99%", ha="left", va="bottom", fontsize=8, color=TEXT_MUTED)
        ax.set_xlabel("卡數（RTX 5090）")
    axes[0].set_title("64 個模型固定，卡數變多", loc="left", fontsize=11)
    axes[1].set_title("卡數、模型數（每卡 6 個）、流量一起放大", loc="left", fontsize=11)
    axes[0].set_ylabel("2 秒內出現第一個字的請求（%）")
    axes[0].set_ylim(0, 102)
    axes[0].legend(fontsize=9, loc="lower right")
    fig.suptitle("模擬推算到 32 張卡（流量 8 倍速，模型 0.5B 到 7B 混用）", x=0.02, ha="left")
    return save(fig, HERE / "out" / "scale" / "scale32.png")


# 超賣校準（#169）每組設定畫哪幾種做法：論文排程、作者程式在模擬和真機都跟單純隨用隨借重疊，不畫
OVERSUB_PANELS = (
    ("5090x2", "2 張 5090、每卡 22 GiB（#110、#152）", ("fixed", "naive", "heat_t50")),
    ("5090x4", "4 張 5090、每卡 22 GiB、10 秒拒絕（#146）", ("fixed", "naive", "migrate_lo")),
    ("5090x4-20GiB", "4 張 5090、每卡 20 GiB、10 秒拒絕（#164）", ("naive", "heat_t50")),
)
OVERSUB_STYLE = {"fixed": MAIN_MODES["fixed"][:2] + ("固定切分",), "naive": MAIN_MODES["naive"][:2] + ("單純隨用隨借",),
                 "heat_t50": ("#8f63de", "P", "照熱度讓位（門檻 50%）"), "migrate_lo": ("#e87ba4", "v", "論文排程＋搬卡")}


def plot_oversub() -> Path:
    """實線是真機（3 輪平均，#146 是 15 輪），虛線空心是模擬；淡色帶是模擬把每一步的時間乘上 0.9 到 1.1 的範圍。"""
    rows = read(HERE / "out" / "oversub" / "results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (setup, title, modes) in zip(axes, OVERSUB_PANELS):
        for mode in modes:
            color, marker, label = OVERSUB_STYLE[mode]
            sel = [r for r in rows if r["setup"] == setup and r["mode"] == mode]
            speeds = sorted({int(r["speedup"]) for r in sel})
            at = {(int(r["speedup"]), r["step_time_scale"]): float(r["sim_attainment"]) * 100 for r in sel}
            real = {int(r["speedup"]): float(r["real_attainment"]) * 100 for r in sel}
            lo = [min(v for (s2, _), v in at.items() if s2 == s) for s in speeds]
            hi = [max(v for (s2, _), v in at.items() if s2 == s) for s in speeds]
            ax.fill_between(speeds, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(speeds, [real[s] for s in speeds], color=color, marker=marker, lw=2, label=f"{label}・真機")
            ax.plot(speeds, [at[(s, "1.0")] for s in speeds], color=color, marker=marker, lw=1.5, ls="--", mfc="white",
                    label=f"{label}・模擬")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_xlabel("流量播放速度（倍）")
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("2 秒內出現第一個字的請求（%）")
    axes[0].set_ylim(40, 100)
    fig.suptitle("超賣校準：模擬對照真機（淡色帶：每一步的時間 ±10%）", x=0.02, ha="left")
    return save(fig, HERE / "out" / "oversub" / "oversub.png")


if __name__ == "__main__":
    for path in (plot_calibration(), plot_scale(), plot_oversub()):
        print(f"寫出 {path}")
