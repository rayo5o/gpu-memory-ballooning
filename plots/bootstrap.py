#!/usr/bin/env python3
"""差距的信賴區間（#167）：兩種做法在同一份流量上的 2 秒達標比例差多少、這個差距可不可信。

每個請求先算各輪達標的比例（3 輪就是 0、1/3、2/3、1），兩種做法相減得到每個請求的差；
差的平均就是兩邊 3 輪平均達標比例的差距。區間用兩種重抽樣估，各重複 10,000 次，取第 2.5 與第 97.5 百分位：

- 請求重抽樣：從全部請求有放回地抽出同樣多筆，算差的平均
- 區塊重抽樣：請求依原始到達時間每 30 秒切成一塊，整塊一起抽。同一段時間的請求會互相影響
  （排隊、讓位），逐筆抽會低估不確定性，所以這種比較保守

兩種區間都不含 0 才算「有差」；都含 0 是「不能說有差」；只有一種含 0 是「不確定」。
方法、結果與限制的白話說明見 docs/小差距的信賴區間.md。核心計算只用標準函式庫，CI 不裝 matplotlib 也能測。

用法（在 repo 根目錄）：
  python3 plots/bootstrap.py           # 寫出 plots/bootstrap/differences.csv、methods.csv，印出 Markdown 表
  python3 plots/bootstrap.py --plot    # 另外畫 plots/bootstrap/differences.png（需要 matplotlib）
"""
import argparse
import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SLO_S = 2.0      # TTFT 目標：請求到達後 2 秒內要出現第一個字，跟主實驗相同
BLOCK_S = 30.0   # 區塊重抽樣每塊多長（秒）；600 秒的流量切成 20 塊
REPS = 10_000
SEED = 167
LEVEL = 0.95

# 結果資料夾。oversub-migrate-fill 的 combined.csv 合併了 #140 的 12 輪與補跑的 3 輪
R110 = "20261102-1247-main-oversub-110"
R152 = "20261105-1132-main-heat-152"
R146 = "20261105-0903-oversub-migrate-fill-146"
R164 = "20261105-2208-oversub-heat-164"
R115 = "20261105-0022-amd-oversub-115"
R161 = "20261105-1712-amd-heat-161"
R219 = "20261128-1658-many-small-219"
R224 = "20261128-2314-skew-migrate-224"


@dataclass(frozen=True)
class Side:
    result: str  # 結果資料夾名稱
    mode: str    # 做法，也就是 <做法>-<輪> 資料夾的前半


@dataclass(frozen=True)
class Comparison:
    group: str   # 「issue 指定」：#167 列的比較；「報告引用」：簡報與摘要用到的其他差距；「後續實驗」：#167 之後才跑的 #219、#224
    label: str   # 前者減後者
    a: Side
    b: Side
    speeds: tuple[int, ...]


# 照熱度讓位一律取熱度門檻 50%（heat_t50），跟簡報與各結果摘要引用的一致
COMPARISONS = (
    Comparison("issue 指定", "搬卡（搬移門檻 0.003）對論文排程（4 張 5090）",
               Side(R146, "migrate_lo"), Side(R146, "paper"), (1, 2)),
    Comparison("issue 指定", "搬卡（搬移門檻 0.1）對論文排程（4 張 5090）",
               Side(R146, "migrate_hi"), Side(R146, "paper"), (1, 2)),
    Comparison("issue 指定", "論文排程對單純隨用隨借（2 張 5090）", Side(R110, "paper"), Side(R110, "naive"), (1, 2, 4, 8)),
    Comparison("issue 指定", "作者程式對單純隨用隨借（2 張 5090）", Side(R110, "author"), Side(R110, "naive"), (1, 2, 4, 8)),
    Comparison("issue 指定", "照熱度讓位對單純隨用隨借（2 張 5090）", Side(R152, "heat_t50"), Side(R110, "naive"), (4, 8)),
    Comparison("報告引用", "照熱度讓位對固定切分（2 張 5090）", Side(R152, "heat_t50"), Side(R110, "fixed"), (4, 8)),
    Comparison("報告引用", "照熱度讓位對單純隨用隨借（4 張 5090，預算 20 GiB）",
               Side(R164, "heat_t50"), Side(R164, "naive"), (4, 8)),
    Comparison("報告引用", "照熱度讓位對單純隨用隨借（4 張 R9700）", Side(R161, "heat_t50"), Side(R115, "naive"), (4, 8)),
    Comparison("報告引用", "照熱度讓位對論文排程（4 張 R9700）", Side(R161, "heat_t50"), Side(R115, "paper"), (4,)),
    Comparison("後續實驗", "論文排程對單純隨用隨借（2 張 5090，每卡醒 4 個 1.5B）",
               Side(R219, "paper"), Side(R219, "naive"), (1, 2, 4, 8)),
    Comparison("後續實驗", "照熱度讓位對單純隨用隨借（2 張 5090，每卡醒 4 個 1.5B）",
               Side(R219, "heat"), Side(R219, "naive"), (1, 2, 4, 8)),
    Comparison("後續實驗", "搬卡（搬移門檻 0.003）對論文排程（4 張 5090，熱門模型集中放置）",
               Side(R224, "migrate"), Side(R224, "paper"), (1, 2, 4, 8)),
)


def per_request_met(runs: list[dict[str, float | None]], slo_s: float) -> dict[str, float]:
    """每個請求在各輪達標的比例（3 輪就是 0、1/3、2/3、1）。各輪必須是同一批請求。"""
    ids = set(runs[0])
    if any(set(r) != ids for r in runs):
        raise ValueError("各輪的請求不一樣，不是同一份流量")
    return {i: sum(1 for r in runs if r[i] is not None and r[i] <= slo_s) / len(runs) for i in ids}


def paired(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """同一個請求兩種做法相減（前者減後者）。請求不一樣代表不是同一份流量，不能配對。"""
    if set(a) != set(b):
        raise ValueError(f"兩邊的請求不一樣（{len(set(a) ^ set(b))} 個對不上），不是同一份流量")
    return {i: a[i] - b[i] for i in a}


percentile = data.percentile  # 線性內插的百分位，跟 #166 的門檻敏感度共用


def _interval(samples: list[float], level: float) -> tuple[float, float]:
    samples.sort()
    tail = (1 - level) / 2
    return percentile(samples, tail), percentile(samples, 1 - tail)


def iid_interval(values: list[float], *, reps: int, rng: random.Random, level: float = LEVEL) -> tuple[float, float]:
    """請求重抽樣的區間：有放回抽出同樣多筆，算平均。

    數值的種類很少（3 輪相減只有 7 種），所以直接抽「每一種各抽到幾筆」（多項分布），
    跟逐筆抽是同一個分布，但快上百倍。Python 3.12 以前沒有 binomialvariate，就改回逐筆抽。
    """
    n = len(values)
    counts: dict[float, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    kinds = sorted(counts)
    probs = [counts[v] / n for v in kinds]
    binomial = getattr(rng, "binomialvariate", None)
    samples = []
    for _ in range(reps):
        if binomial is None:
            samples.append(sum(rng.choices(kinds, weights=probs, k=n)) / n)
            continue
        left, p_left, total = n, 1.0, 0.0
        for v, p in zip(kinds[:-1], probs[:-1]):
            if left == 0:
                break
            # 剩下的機率一路相減，浮點誤差可能讓比例略超出 0 到 1，夾回來
            share = min(1.0, max(0.0, p / p_left)) if p_left > 1e-12 else 1.0
            k = binomial(left, share)
            total += v * k
            left -= k
            p_left -= p
        total += kinds[-1] * left
        samples.append(total / n)
    return _interval(samples, level)


def block_interval(values: list[float], blocks: list[int], *, reps: int, rng: random.Random,
                   level: float = LEVEL) -> tuple[float, float]:
    """區塊重抽樣的區間：同一區塊的請求整塊一起抽，抽出跟原本一樣多塊，算抽到的所有請求的平均。"""
    sums: dict[int, float] = {}
    sizes: dict[int, int] = {}
    for v, b in zip(values, blocks, strict=True):
        sums[b] = sums.get(b, 0.0) + v
        sizes[b] = sizes.get(b, 0) + 1
    keys = sorted(sums)
    samples = []
    for _ in range(reps):
        picks = rng.choices(keys, k=len(keys))
        samples.append(sum(sums[k] for k in picks) / sum(sizes[k] for k in picks))
    return _interval(samples, level)


def verdict(iid: tuple[float, float], block: tuple[float, float]) -> str:
    """兩種區間都不含 0 而且同方向才算有差。"""
    excludes = [lo > 0 or hi < 0 for lo, hi in (iid, block)]
    if all(excludes) and (iid[0] > 0) == (block[0] > 0):
        return "有差"
    if not any(excludes):
        return "不能說有差"
    return "不確定"


def analyze(results: Path, comparisons=COMPARISONS, *, slo_s: float = SLO_S, block_s: float = BLOCK_S,
            reps: int = REPS, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """回傳（差距的每一列, 各做法本身的每一列）。數字都是比例（0 到 1），寫檔時才換成百分點。"""
    runs_cache: dict[Side, dict[int, list[dict]]] = {}
    arrivals_cache: dict[str, dict[str, float]] = {}

    def runs(side: Side, speed: int) -> list[dict]:
        if side not in runs_cache:
            runs_cache[side] = data.load_ttft(results / side.result, {side.mode}).get(side.mode, {})
        if speed not in runs_cache[side]:
            raise ValueError(f"{side.result} 沒有 {side.mode} 的 {speed} 倍速結果")
        return runs_cache[side][speed]

    def blocks_of(result: str, ids: list[str]) -> list[int]:
        if result not in arrivals_cache:
            arrivals_cache[result] = data.request_arrivals(results / result / "trace.jsonl")
        arrivals = arrivals_cache[result]
        return [int(arrivals[i] // block_s) for i in ids]

    def rng(*key) -> random.Random:
        return random.Random(":".join(str(k) for k in (seed, *key)))  # 字串當種子，結果不受計算順序影響

    diffs, methods, seen = [], [], set()
    for comp in comparisons:
        for speed in comp.speeds:
            met = {}
            for side in (comp.a, comp.b):
                met[side] = per_request_met(runs(side, speed), slo_s)
                if (side, speed) in seen:
                    continue
                seen.add((side, speed))
                ids = sorted(met[side])
                values = [met[side][i] for i in ids]
                per_round = [data.attainment(r, slo_s) for r in runs(side, speed)]
                methods.append({
                    "result": side.result, "mode": side.mode, "speedup": speed, "requests": len(ids),
                    "rounds": len(per_round), "estimate": sum(values) / len(values),
                    "round_low": min(per_round), "round_high": max(per_round),
                    "iid": iid_interval(values, reps=reps, rng=rng("method", side, speed)),
                    "block": block_interval(values, blocks_of(side.result, ids), reps=reps,
                                            rng=rng("method-block", side, speed)),
                })
            d = paired(met[comp.a], met[comp.b])
            ids = sorted(d)
            values = [d[i] for i in ids]
            iid = iid_interval(values, reps=reps, rng=rng("diff", comp.label, speed))
            block = block_interval(values, blocks_of(comp.a.result, ids), reps=reps,
                                   rng=rng("diff-block", comp.label, speed))
            diffs.append({
                "group": comp.group, "label": comp.label, "speedup": speed, "requests": len(ids),
                "a": comp.a, "b": comp.b, "estimate": sum(values) / len(values),
                "iid": iid, "block": block, "verdict": verdict(iid, block),
            })
    return diffs, methods


def pp(x: float) -> float:
    """比例換成百分點，取兩位小數。"""
    return round(x * 100, 2)


def write_csv(diffs: list[dict], methods: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "differences.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "comparison", "speedup", "requests", "a_result", "a_mode", "b_result", "b_mode",
                    "estimate_pp", "iid_low_pp", "iid_high_pp", "block_low_pp", "block_high_pp", "verdict"])
        for r in diffs:
            w.writerow([r["group"], r["label"], r["speedup"], r["requests"], r["a"].result, r["a"].mode,
                        r["b"].result, r["b"].mode, pp(r["estimate"]), pp(r["iid"][0]), pp(r["iid"][1]),
                        pp(r["block"][0]), pp(r["block"][1]), r["verdict"]])
    with open(out / "methods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["result", "mode", "speedup", "requests", "rounds", "attainment_pct", "round_low_pct",
                    "round_high_pct", "iid_low_pct", "iid_high_pct", "block_low_pct", "block_high_pct"])
        for r in methods:
            w.writerow([r["result"], r["mode"], r["speedup"], r["requests"], r["rounds"], pp(r["estimate"]),
                        pp(r["round_low"]), pp(r["round_high"]), pp(r["iid"][0]), pp(r["iid"][1]),
                        pp(r["block"][0]), pp(r["block"][1])])


def signed(x: float) -> str:
    """百分點，一位小數，負號用全形減號，跟 docs 其他地方一致。"""
    s = f"{x * 100:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s.replace("-", "−")


def markdown(diffs: list[dict]) -> str:
    lines = ["| 比較（前者減後者） | 播放速度 | 差距 | 請求重抽樣 95% 區間 | 30 秒區塊重抽樣 95% 區間 | 判讀 |",
             "|---|---|---|---|---|---|"]
    for r in diffs:
        lines.append(f"| {r['label']} | {r['speedup']} 倍 | {signed(r['estimate'])} | "
                     f"{signed(r['iid'][0])} 到 {signed(r['iid'][1])} | "
                     f"{signed(r['block'][0])} 到 {signed(r['block'][1])} | {r['verdict']} |")
    return "\n".join(lines)


def plot(diffs: list[dict], out: Path) -> Path:
    """每列一個比較：灰色粗線是 30 秒區塊重抽樣的區間，藍色細線是請求重抽樣的區間，黑點是差距。"""
    from make_all import GRID, SERIES, TEXT, TEXT_MUTED, plt  # 需要 matplotlib，只有畫圖時才載入

    fig, ax = plt.subplots(figsize=(11, 0.42 * len(diffs) + 1.4))
    ys = list(range(len(diffs)))[::-1]
    for y, r in zip(ys, diffs):
        ax.plot([pp(r["block"][0]), pp(r["block"][1])], [y, y], color="#c9c4b8", linewidth=8,
                solid_capstyle="butt")
        ax.plot([pp(r["iid"][0]), pp(r["iid"][1])], [y, y], color=SERIES[0], linewidth=2.5)
        ax.plot([pp(r["estimate"])], [y], "o", color=TEXT, markersize=5)
        ax.text(1.01, y, r["verdict"], transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                color=TEXT if r["verdict"] == "有差" else TEXT_MUTED)
    ax.axvline(0, color=TEXT_MUTED, linewidth=1)
    ax.set_yticks(ys, [f"{r['label']}，{r['speedup']} 倍速" for r in diffs], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("2 秒達標比例的差距（百分點，前者減後者）")
    ax.set_title("差距的 95% 信賴區間：區間跨過 0 就不能說有差", loc="left", fontsize=11)
    handles = [plt.Line2D([], [], color="#c9c4b8", linewidth=8, label="30 秒區塊重抽樣（較保守）"),
               plt.Line2D([], [], color=SERIES[0], linewidth=2.5, label="請求重抽樣"),
               plt.Line2D([], [], color=TEXT, marker="o", linestyle="", label="差距")]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "differences.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 主控台預設不是 UTF-8
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=HERE / "bootstrap")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--block-s", type=float, default=BLOCK_S, help="區塊重抽樣每塊幾秒")
    ap.add_argument("--plot", action="store_true", help="另外畫 differences.png（需要 matplotlib）")
    args = ap.parse_args()

    diffs, methods = analyze(args.results, reps=args.reps, seed=args.seed, block_s=args.block_s)
    write_csv(diffs, methods, args.out)
    print(markdown(diffs))
    print(f"\n寫出 {args.out / 'differences.csv'}（{len(diffs)} 列）、{args.out / 'methods.csv'}（{len(methods)} 列）")
    if args.plot:
        print(f"畫出 {plot(diffs, args.out)}")


if __name__ == "__main__":
    main()
