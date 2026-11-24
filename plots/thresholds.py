#!/usr/bin/env python3
"""TTFT 門檻敏感度（#166）：超賣實驗換成 2 秒以外的門檻，各做法的達標比例怎麼變。

TTFT 是請求到達後、第一個字出現前的等待時間。主實驗只報 2 秒內的比例，但 2 秒是 #16 自己訂的，
原始流量沒有延遲目標。這裡從逐筆紀錄（requests.jsonl 的 ttft_from_arrival_s）重算每個門檻的達標比例，
分母是全部請求（含失敗與被拒絕），另外算有回應的比例、有回應的請求 TTFT 的中位數與第 95 百分位，都是 3 輪平均。
說明見 docs/門檻敏感度.md。核心計算在 data.ttft_summary，只用標準函式庫，CI 不裝 matplotlib 也能測。

用法（在 repo 根目錄）：
  python3 plots/thresholds.py           # 寫出 plots/thresholds/summary.csv，印出 Markdown 表
  python3 plots/thresholds.py --plot    # 另外畫每種設定一張圖（需要 matplotlib）
"""
import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SLOS = (2.0, 5.0, 10.0, 30.0, 60.0)  # 表格列的門檻（秒）
CURVE_SLOS = tuple(round(0.5 * 2 ** (i / 4), 3) for i in range(33))  # 畫曲線用：0.5 到 128 秒，等比 33 點
PLOT_SPEEDS = (4, 8)

# 結果資料夾。oversub-migrate-fill 的 combined.csv 合併了 #140 的 12 輪與補跑的 3 輪
R110 = "20261102-1247-main-oversub-110"
R121 = "20261103-0941-main-maxawake-121"
R152 = "20261105-1132-main-heat-152"
R146 = "20261105-0903-oversub-migrate-fill-146"
R164 = "20261105-2208-oversub-heat-164"
R115 = "20261105-0022-amd-oversub-115"
R161 = "20261105-1712-amd-heat-161"


@dataclass(frozen=True)
class Line:
    result: str
    mode: str
    label: str
    plot: bool = True  # 表格全部列；圖只畫 plot=True 的，不然線太多


@dataclass(frozen=True)
class Setup:
    key: str     # 圖檔名
    title: str
    note: str    # 寫在圖上的設定差異
    lines: tuple[Line, ...]


SETUPS = (
    Setup("5090x2", "2 張 5090、8 個模型（#110、#121、#152）", "沒有拒絕：等再久都會回應", (
        Line(R110, "fixed", "固定切分"),
        Line(R110, "naive", "單純隨用隨借"),
        Line(R110, "paper", "論文的排程"),
        Line(R110, "author", "作者程式的做法"),
        Line(R152, "heat_t50", "照熱度讓位（門檻 50%）"),
        Line(R152, "heat_t20", "照熱度讓位（門檻 20%）", False),
        Line(R152, "heat_t100", "照熱度讓位（門檻 100%）", False),
        Line(R121, "naive_n20", "單純隨用隨借＋最多醒 20 秒", False),
        Line(R121, "paper_n20", "論文的排程＋最多醒 20 秒", False),
        Line(R121, "author_n20", "作者程式的做法＋最多醒 20 秒", False),
        Line(R121, "naive_n5", "單純隨用隨借＋最多醒 5 秒", False),
        Line(R121, "paper_n5", "論文的排程＋最多醒 5 秒", False),
        Line(R121, "author_n5", "作者程式的做法＋最多醒 5 秒", False),
    )),
    Setup("5090x4", "4 張 5090、16 個模型（#146、#164）", "到達 10 秒還沒回第一個字就拒絕", (
        Line(R146, "fixed", "固定切分"),
        Line(R146, "naive", "單純隨用隨借（每卡 22 GiB）"),
        Line(R146, "paper", "論文的排程"),
        Line(R146, "migrate_lo", "論文的排程＋搬卡（門檻 0.003）"),
        Line(R146, "migrate_hi", "論文的排程＋搬卡（門檻 0.1）", False),
        Line(R164, "naive", "單純隨用隨借（每卡 20 GiB）"),
        Line(R164, "heat_t50", "照熱度讓位（門檻 50%，每卡 20 GiB）"),
        Line(R164, "heat_t20", "照熱度讓位（門檻 20%，每卡 20 GiB）", False),
        Line(R164, "heat_t100", "照熱度讓位（門檻 100%，每卡 20 GiB）", False),
    )),
    Setup("r9700x4", "4 張 R9700、16 個模型（#115、#161）", "沒有拒絕：等再久都會回應", (
        Line(R115, "fixed", "固定切分"),
        Line(R115, "naive", "單純隨用隨借"),
        Line(R115, "paper", "論文的排程"),
        Line(R115, "author", "作者程式的做法"),
        Line(R161, "heat_t50", "照熱度讓位（門檻 50%）"),
        Line(R161, "heat_t20", "照熱度讓位（門檻 20%）", False),
        Line(R161, "heat_t100", "照熱度讓位（門檻 100%）", False),
    )),
)


def analyze(results: Path, setups=SETUPS, slos=SLOS) -> list[dict]:
    """每個（設定, 做法, 倍速）一列：data.ttft_summary 的結果加上設定與做法。"""
    cache: dict[str, dict] = {}
    rows = []
    for setup in setups:
        for line in setup.lines:
            if line.result not in cache:
                cache[line.result] = data.load_ttft(results / line.result)
            speeds = cache[line.result].get(line.mode)
            if not speeds:
                raise ValueError(f"{line.result} 沒有 {line.mode} 的結果")
            for speed in sorted(speeds):
                rows.append({"setup": setup, "line": line, "speedup": speed,
                             **data.ttft_summary(speeds[speed], slos)})
    return rows


def slo_label(s: float) -> str:
    return f"{s:g}"


def write_csv(rows: list[dict], path: Path, slos=SLOS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["setup", "result", "mode", "label", "speedup", "rounds", "requests",
                    *[f"attainment_{slo_label(s)}s_pct" for s in slos],
                    "responded_pct", "ttft_median_s", "ttft_p95_s"])
        for r in rows:
            w.writerow([r["setup"].key, r["line"].result, r["line"].mode, r["line"].label, r["speedup"],
                        r["rounds"], round(r["requests"]), *[round(r["attainment"][s] * 100, 2) for s in slos],
                        round(r["responded"] * 100, 2), round(r["median_s"], 3), round(r["p95_s"], 2)])


def seconds(x: float) -> str:
    return f"{x:.2f}" if x < 1 else f"{x:.1f}" if x < 10 else f"{x:.0f}"


def markdown(rows: list[dict], speeds=PLOT_SPEEDS, slos=SLOS) -> str:
    """每種設定一張表，只列 speeds 的倍速；全部倍速在 summary.csv。"""
    out = []
    for setup in dict.fromkeys(r["setup"] for r in rows):
        out += [f"### {setup.title}", "",
                "| 做法 | 倍速 | " + " | ".join(f"{slo_label(s)} 秒" for s in slos)
                + " | 有回應 | TTFT 中位數 | TTFT 第 95 百分位 |",
                "|---|---|" + "---|" * len(slos) + "---|---|---|"]
        for r in rows:
            if r["setup"] is setup and r["speedup"] in speeds:
                out.append(f"| {r['line'].label} | {r['speedup']} 倍 | "
                           + " | ".join(f"{r['attainment'][s] * 100:.1f}%" for s in slos)
                           + f" | {r['responded'] * 100:.1f}% | {seconds(r['median_s'])} 秒 | "
                           f"{seconds(r['p95_s'])} 秒 |")
        out.append("")
    return "\n".join(out)


def plot(results: Path, out: Path, setups=SETUPS) -> list[Path]:
    """每種設定一張圖，左右是 4、8 倍速。橫軸是 TTFT 門檻（對數），縱軸是達標比例；虛線標出主實驗用的 2 秒。"""
    from make_all import MAIN_MODES, TEXT_MUTED, plt, save  # 需要 matplotlib，只有畫圖時才載入

    styles = {"fixed": MAIN_MODES["fixed"][:2], "naive": MAIN_MODES["naive"][:2], "paper": MAIN_MODES["paper"][:2],
              "author": MAIN_MODES["author"][:2], "heat_t50": ("#8f63de", "P"), "migrate_lo": ("#e87ba4", "v")}
    paths = []
    for setup in setups:
        lines = [ln for ln in setup.lines if ln.plot]
        fig, axes = plt.subplots(1, len(PLOT_SPEEDS), figsize=(11, 4.4), sharey=True)
        for ax, speed in zip(axes, PLOT_SPEEDS):
            for ln in lines:
                runs = data.load_ttft(results / ln.result, {ln.mode})[ln.mode][speed]
                curve = data.ttft_summary(runs, CURVE_SLOS)["attainment"]
                color, marker = styles[ln.mode]
                # 同一張圖有兩個 naive（#146 每卡 22 GiB、#164 20 GiB）：後者用虛線
                dashed = ln.result == R164 and ln.mode == "naive"
                ax.plot(CURVE_SLOS, [curve[s] * 100 for s in CURVE_SLOS], color=color, lw=2,
                        ls="--" if dashed else "-", marker=marker, ms=5, markevery=4, label=ln.label)
            ax.axvline(2, color=TEXT_MUTED, lw=1, ls=":")
            ax.text(2, 1, " 2 秒", transform=ax.get_xaxis_transform(), fontsize=8, color=TEXT_MUTED, va="top")
            ax.set_xscale("log", base=2)
            ticks = [0.5, 1, 2, 5, 10, 30, 60, 120]
            ax.set_xticks(ticks, [slo_label(t) for t in ticks])
            ax.set_xlabel("TTFT 門檻（秒，對數刻度）")
            ax.set_title(f"{speed} 倍速", loc="left", fontsize=11)
        axes[0].set_ylabel("門檻內出現第一個字的請求（%）")
        axes[0].set_ylim(0, 102)
        axes[0].legend(fontsize=8, loc="lower right")
        fig.suptitle(f"{setup.title}：換 TTFT 門檻後的達標比例（3 輪平均；{setup.note}）", x=0.02, ha="left",
                     fontsize=11)
        paths.append(save(fig, out / f"{setup.key}.png"))
    return paths


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 主控台預設不是 UTF-8
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=HERE / "thresholds")
    ap.add_argument("--plot", action="store_true", help="另外畫每種設定一張圖（需要 matplotlib）")
    args = ap.parse_args()

    rows = analyze(args.results)
    write_csv(rows, args.out / "summary.csv")
    print(markdown(rows))
    print(f"寫出 {args.out / 'summary.csv'}（{len(rows)} 列）")
    if args.plot:
        for path in plot(args.results, args.out):
            print(f"畫出 {path}")


if __name__ == "__main__":
    main()
