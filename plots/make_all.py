#!/usr/bin/env python3
"""從 results/ 重畫所有圖，輸出到 plots/<結果名稱>/*.png。

每份結果依資料夾名稱裡的實驗名稱，交給 PLOTTERS 裡對應的函式畫。
還沒有畫法的實驗會列出來並略過，不算錯誤。要加新實驗的圖：
在 data.py 加 load_<實驗名稱>，在這裡加 plot_<實驗名稱>，再登記到 PLOTTERS。

用法（需要 matplotlib：pip install matplotlib）：
  python3 plots/make_all.py
  python3 plots/make_all.py --results results --out plots
"""
import argparse
import logging
import sys
from pathlib import Path

import data

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    sys.exit("需要 matplotlib：pip install matplotlib")

# 找不到某個字型的粗細時會一直警告，不影響結果
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# 類別色依序取用，不循環。顏色跟著對象走：模型 A／kvcached 用第 1 色，模型 B／fixed 用第 2 色
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
PHASE_FILL = "#efeeea"

plt.rcParams.update({
    # 中文字型依序找，筆電上 Windows、macOS、Linux 都有其中一個
    "font.sans-serif": ["Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC", "Heiti TC",
                        "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_MUTED,
    "axes.titlecolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "legend.frameon": False,
    "figure.dpi": 150,
})


def short_model(name: str) -> str:
    return name.removeprefix("Qwen2.5-").removesuffix("-Instruct")


def bar_labels(ax, bars, fmt: str) -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=TEXT)


def plot_smoke_test(result_dir: Path, out_dir: Path) -> list[Path]:
    d = data.load_smoke_test(result_dir)
    made = []

    fig, ax = plt.subplots(figsize=(8, 4))
    for p in d["phases"]:
        if not p["name"].startswith("idle"):
            ax.axvspan(p["start"], p["end"], color=PHASE_FILL, lw=0)
            ax.text((p["start"] + p["end"]) / 2, 1.0, p["label"], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color=TEXT_MUTED)
    for color, s in zip(SERIES, d["series"]):
        ax.plot(s["t"], s["gb"], color=color, lw=2, label=f"模型 {s['key']}（{short_model(s['name'])}）")
    ax.axhline(make_replay_capacity_gb(), color=TEXT_MUTED, lw=1, ls="--")
    t_end = max(max(s["t"]) for s in d["series"])
    ax.text(t_end, make_replay_capacity_gb(), "整張卡 ", ha="right", va="bottom", fontsize=8, color=TEXT_MUTED)
    ax.set_xlim(0, t_end)
    ax.set_ylim(0, make_replay_capacity_gb() * 1.08)
    ax.set_xlabel("經過時間（秒）")
    ax.set_ylabel("GPU 記憶體（GB）")
    ax.set_title("同一張卡上兩個模型的記憶體，隨負載伸縮", pad=20, loc="left")
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    made.append(save(fig, out_dir / "memory_timeline.png"))

    fig, ax = plt.subplots(figsize=(6, 4))
    groups = [("alone", "單獨壓"), ("both", "兩個一起壓")]
    width = 0.36
    for i, (color, model) in enumerate(zip(SERIES, ("A", "B"))):
        xs = [g + (i - 0.5) * width for g in range(len(groups))]
        ys = [d["ttft"].get((model, phase), 0) for phase, _ in groups]
        bars = ax.bar(xs, ys, width - 0.04, color=color, label=f"模型 {model}")
        bar_labels(ax, bars, "{:,.0f} ms")
    ax.set_xticks(range(len(groups)), [label for _, label in groups])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("平均 TTFT（毫秒）")
    ax.set_title("第一個字出現前的等待時間", loc="left")
    ax.legend(fontsize=9)
    made.append(save(fig, out_dir / "ttft_by_phase.png"))
    return made


def plot_launch_check(result_dir: Path, out_dir: Path) -> list[Path]:
    rows = data.load_launch_check(result_dir)
    modes = [("kvcached", "kvcached（互借記憶體）"), ("fixed", "fixed（固定切分，對照組）")]
    rounds = sorted({r["round"] for r in rows})
    by_key = {(r["mode"], r["round"]): r for r in rows}
    width = 0.36
    made = []

    for field, fmt, ylabel, title, name in (
        ("mem_gb", "{:.1f}", "8 個模型合計 GPU 記憶體（GB）", "剛開好、還沒有請求時佔用的記憶體", "startup_memory.png"),
        ("startup_s", "{:.1f}", "8 個模型全部就緒（秒）", "啟動時間", "startup_time.png"),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for i, (color, (mode, label)) in enumerate(zip(SERIES, modes)):
            xs = [j + (i - 0.5) * width for j in range(len(rounds))]
            ys = [by_key[(mode, r)][field] or 0 for r in rounds]
            bars = ax.bar(xs, ys, width - 0.04, color=color, label=label)
            bar_labels(ax, bars, fmt)
        if field == "mem_gb":
            cap = 4 * make_replay_capacity_gb()
            ax.axhline(cap, color=TEXT_MUTED, lw=1, ls="--")
            ax.text(len(rounds) - 0.5, cap, "4 張卡總量 ", ha="right", va="bottom", fontsize=8, color=TEXT_MUTED)
            ax.set_ylim(0, cap * 1.12)
        ax.set_xticks(range(len(rounds)), [f"第 {r} 輪" for r in rounds])
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
        made.append(save(fig, out_dir / name))
    return made


def plot_wake_latency(result_dir: Path, out_dir: Path) -> list[Path]:
    rows = data.load_wake_latency(result_dir)
    xs = range(len(rows))
    # 兩種時間差上百倍，放同一個軸會看不到喚醒，所以分左右兩張，各自的 y 軸
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, color, field, title in (
        (axes[0], SERIES[0], "wake_s", "休眠後喚醒到能回應"),
        (axes[1], SERIES[1], "cold_s", "從零啟動到能回應（對照組）"),
    ):
        means = [sum(r[field]) / len(r[field]) for r in rows]
        bars = ax.bar(xs, means, 0.6, color=color)
        bar_labels(ax, bars, "{:.2f} 秒" if field == "wake_s" else "{:.1f} 秒")
        # 每一次的量測畫成小點，看得出 5 次之間差多少
        for x, r in zip(xs, rows):
            ax.scatter([x] * len(r[field]), r[field], s=10, color=TEXT, zorder=3, linewidths=0)
        ax.set_xticks(xs, [r["model"] for r in rows])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("模型參數量")
        ax.set_ylabel("秒（5 次平均，黑點是每一次）")
        ax.set_title(title, loc="left", fontsize=11)
    ratio = [sum(r["cold_s"]) / sum(r["wake_s"]) * len(r["wake_s"]) / len(r["cold_s"]) for r in rows]
    fig.suptitle(f"喚醒比從零啟動快 {min(ratio):.0f} 到 {max(ratio):.0f} 倍", x=0.02, ha="left", color=TEXT)
    return [save(fig, out_dir / "wake_vs_cold.png")]


# 主實驗四種做法的顏色與名稱固定，不管哪張圖只畫到其中幾種
MAIN_MODES = {
    "fixed": (SERIES[1], "o", "固定切分（對照組）"),
    "kvcached": (SERIES[0], "s", "只開 kvcached"),
    # 超賣實驗沒有 kvcached 這條線，naive 扮演同一個角色（只借記憶體、不排程），沿用它的顏色
    "naive": (SERIES[0], "s", "單純隨用隨借"),
    "paper": (SERIES[2], "^", "論文的排程"),
    "author": (SERIES[3], "D", "作者程式的做法"),
}


def plot_main(modes: dict, out_dir: Path, *, title: str = "8 個模型擠在 2 張卡，重播真實流量",
              attainment_min: float = 80, notes: tuple[str, str] = ("", ""), styles: dict | None = None,
              notes_y: tuple[float, float] = (0.35, 0.08)) -> list[Path]:
    """左：2 秒內回應的比例；右：最慢 5% 請求的 TTFT。點是 3 輪平均，直線範圍是 3 輪的最小到最大。
    styles 是 {做法: (顏色, 標記, 圖例名稱, 線型)}，圖例名稱給 None 就不列進圖例；沒給就用 MAIN_MODES、實線。"""
    styles = styles or {m: (*v, "-") for m, v in MAIN_MODES.items()}
    ticks = sorted({s for m in modes.values() for s in m})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for field, ax in (("attainment", axes[0]), ("ttft_p95_s", axes[1])):
        for mode, (color, marker, label, ls) in styles.items():
            if mode not in modes:
                continue
            # 整輪沒有成功的請求就沒有 p95，那個點不畫
            points = [(s, [r[field] for r in modes[mode][s] if r[field] is not None]) for s in sorted(modes[mode])]
            speeds, vals = zip(*[(s, v) for s, v in points if v]) if any(v for _, v in points) else ((), ())
            scale = 100 if field == "attainment" else 1
            means = [sum(v) / len(v) * scale for v in vals]
            # 3 輪數字一樣時平均會有浮點誤差，範圍可能算出極小的負數，matplotlib 不接受
            lows = [max(m - min(v) * scale, 0) for m, v in zip(means, vals)]
            highs = [max(max(v) * scale - m, 0) for m, v in zip(means, vals)]
            ax.errorbar(speeds, means, yerr=[lows, highs], color=color, marker=marker, ms=6, lw=2, ls=ls,
                        capsize=3, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_xlabel("流量播放速度（倍）")
    perfect = [styles[m][2] for m in styles
               if m in modes and styles[m][2] and all(r["attainment"] == 1 for rs in modes[m].values() for r in rs)]
    if len(perfect) > 1:
        # 每輪都 100% 的做法線會完全疊在一起，寫出來免得以為少畫了
        axes[0].text(0.5, 0.6, "、".join(perfect) + "\n每次都 100%，線重疊", transform=axes[0].transAxes,
                     ha="center", va="top", fontsize=8, color=TEXT_MUTED)
    axes[0].set_ylim(attainment_min, 101)
    axes[0].set_ylabel("2 秒內出現第一個字的請求（%）")
    axes[0].set_title("TTFT 達標比例", loc="left", fontsize=11)
    axes[1].axhline(2, color=TEXT_MUTED, lw=1, ls="--")
    axes[1].text(2, 2, " 目標 2 秒", va="bottom", fontsize=8, color=TEXT_MUTED)
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel("秒")
    axes[1].set_title("最慢 5% 請求的 TTFT（p95）", loc="left", fontsize=11)
    axes[0].legend(fontsize=9, loc="lower left")
    for ax, note, y in zip(axes, notes, notes_y):
        if note:
            ax.text(0.97, y, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT_MUTED)
    fig.suptitle(title, x=0.02, ha="left", color=TEXT)
    return [save(fig, out_dir / "main_attainment.png")]


def plot_main_baseline(result_dir: Path, out_dir: Path) -> list[Path]:
    return plot_main(data.load_replay_results(result_dir), out_dir)


def plot_main_router(result_dir: Path, out_dir: Path) -> list[Path]:
    """第二階段的兩種做法，加上同一個 results/ 裡最新一份 main-baseline 的兩種，畫成四條線的主圖。"""
    modes = data.load_replay_results(result_dir)
    baselines = sorted(p for p in result_dir.parent.iterdir() if data.experiment_name(p) == "main-baseline")
    if baselines:
        modes = {**data.load_replay_results(baselines[-1]), **modes}
    return plot_main(modes, out_dir)


def plot_main_oversub(result_dir: Path, out_dir: Path) -> list[Path]:
    """超賣主實驗（#100）：達標比例掉到 50% 多，y 軸從 0 開始。"""
    return plot_main(data.load_replay_results(result_dir), out_dir, attainment_min=0,
                     title="超賣：每張卡 2 個 7B + 2 個 3B，權重超過卡的記憶體",
                     notes=("三種動態做法的線幾乎重疊", "固定切分只算放上卡的請求，\n沒放上卡的直接失敗、沒有 TTFT"))


def plot_main_maxawake(result_dir: Path, out_dir: Path) -> list[Path]:
    """讓位加上時間上限（#112），跟最新一份 main-oversub（#100）畫在同一張。
    顏色是做法、線型是上限：實線沒有上限（#100）、虛線 N = 20 秒、點線 N = 5 秒。"""
    modes = data.load_replay_results(result_dir)
    oversub = sorted(p for p in result_dir.parent.iterdir() if data.experiment_name(p) == "main-oversub")
    if oversub:
        modes = {**data.load_replay_results(oversub[-1]), **modes}
    styles = {m: (*MAIN_MODES[m], "-") for m in ("fixed", "naive", "paper", "author")}
    for n, ls in ((20, "--"), (5, ":")):
        for m in ("naive", "paper", "author"):
            color, marker, _ = MAIN_MODES[m]
            styles[f"{m}_n{n}"] = (color, marker, None, ls)
    return plot_main(modes, out_dir, attainment_min=0, styles=styles,
                     title="超賣時限制連續醒著的時間：換人越勤，達標越少",
                     notes=("線型：實線沒有上限、虛線 N = 20 秒、點線 N = 5 秒\n同一種線型的三種做法幾乎重疊",
                            "固定切分只算放上卡的請求"), notes_y=(0.86, 0.08))


def make_replay_capacity_gb() -> float:
    return data.make_replay.RTX5090_MIB / data.MIB_PER_GB


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


PLOTTERS = {
    "smoke-test": plot_smoke_test,
    "launch-check": plot_launch_check,
    "wake-latency": plot_wake_latency,
    "main-baseline": plot_main_baseline,
    "main-router": plot_main_router,
    "main-oversub": plot_main_oversub,
    "main-maxawake": plot_main_maxawake,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()

    made, skipped, failed = 0, [], []
    for result_dir in sorted(p for p in args.results.iterdir() if p.is_dir()):
        plotter = PLOTTERS.get(data.experiment_name(result_dir) or "")
        if plotter is None:
            skipped.append(result_dir.name)
            continue
        try:
            for path in plotter(result_dir, args.out / result_dir.name):
                print(f"已畫 {path.relative_to(args.out.parent) if path.is_relative_to(args.out.parent) else path}")
                made += 1
        except (OSError, ValueError, KeyError) as e:
            failed.append(f"{result_dir.name}：{e}")

    print(f"共 {made} 張圖")
    if skipped:
        print("還沒有畫法，略過：" + "、".join(skipped))
    if failed:
        print("畫圖失敗：\n  " + "\n  ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
