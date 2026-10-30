#!/usr/bin/env python3
"""用 Chutes 公開流量重現 Prism 論文第 3 節的分析。

論文的定義：一個模型「活躍」＝ 至少有一個請求正在處理。
做法：把同一個模型重疊的請求合併成「忙碌區間」，區間以外就是閒置。
從忙碌區間算出：
  1. 同時活躍的模型比例（論文：平均 23% 到 50%）
  2. 活躍組合每小時變化幾次（論文：54 到 766 次）。任一模型開始或結束忙碌就算一次
  3. 每個模型的閒置比例（論文 Novita 資料：平均超過 70%）

只看請求數最多的前 N 個模型（預設 50），規模跟論文的 16 到 129 個模型相當。
Chutes 有幾千個請求極少的模型，全算進去比例會被拉得很低，那樣不公平。

用法：
  python traces/chutes/analyze.py                  # 用 data/requests-00000.parquet
  python traces/chutes/analyze.py --top 16 --shard 0
輸出：traces/chutes/figures/ 下的 3 張圖和 summary.json
"""
import argparse
import json
from pathlib import Path

import duckdb
import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "figures"
CELL_S = 180  # 熱圖每格 3 分鐘，跟論文圖 1(a) 一樣
MAX_REQ_S = 3600  # 沒有結束時間或超過 1 小時的請求，最多算 1 小時，避免異常值把模型整段塗成忙碌

# 圖的配色（與 dashboard 同一套）
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#7a7974", "#e3e1db"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei"],
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 150,
})


def merge_busy(s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """把一個模型的請求（已依開始時間排序）合併成忙碌區間：開始時間晚於之前所有請求的最晚結束，就是新區間。"""
    run_end = np.maximum.accumulate(e)
    new = np.empty(len(s), dtype=bool)
    new[0] = True
    new[1:] = s[1:] > run_end[:-1]
    first = np.flatnonzero(new)
    last = np.append(first[1:] - 1, len(s) - 1)
    return np.column_stack([s[first], run_end[last]])


def merge_gaps(iv: np.ndarray, gap: float) -> np.ndarray:
    """忙碌區間之間的空檔短於 gap 秒就當作沒閒置，合併起來。gap=0 就是原本的區間。"""
    if len(iv) == 0 or gap <= 0:
        return iv
    new = np.empty(len(iv), dtype=bool)
    new[0] = True
    new[1:] = iv[1:, 0] - iv[:-1, 1] >= gap
    first = np.flatnonzero(new)
    last = np.append(first[1:] - 1, len(iv) - 1)
    return np.column_stack([iv[first, 0], iv[last, 1]])


GAPS = [0, 1, 10, 60, 300]  # 「閒置至少幾秒才算閒置」，圖 3 左用


def busy_intervals(con, src: str, top: int):
    """回傳 (時間長度秒, 模型清單, {模型: 忙碌區間 ndarray(k, 2)}, 每格請求數)。

    一次只把一個模型的請求讀進記憶體，最大的模型約幾千萬筆，幾百 MB 以內。
    """
    s_expr = "epoch(started_at)"
    e_expr = f"least(epoch(coalesce(completed_at, started_at)), epoch(started_at) + {MAX_REQ_S})"
    t0, t1 = con.execute(f"SELECT min({s_expr}), max({e_expr}) FROM '{src}'").fetchone()
    models = [r[0] for r in con.execute(f"""
        SELECT chute_id FROM '{src}' GROUP BY chute_id ORDER BY count(*) DESC LIMIT {top}
    """).fetchall()]

    intervals = {}
    for i, cid in enumerate(models):
        r = con.execute(f"""
            SELECT {s_expr} - {t0} AS s, {e_expr} - {t0} AS e FROM '{src}' WHERE chute_id = $c ORDER BY s
        """, {"c": cid}).fetchnumpy()
        intervals[cid] = merge_busy(np.asarray(r["s"], dtype=float), np.asarray(r["e"], dtype=float))
        print(f"  {i + 1}/{len(models)} {cid[:8]}：{len(r['s']):,} 個請求，{len(intervals[cid]):,} 段忙碌", flush=True)

    # 每格（3 分鐘）每個模型開始了幾個請求，熱圖用
    counts = con.execute(f"""
        SELECT chute_id, floor(({s_expr} - {t0}) / {CELL_S})::BIGINT AS cell, count(*) AS n
        FROM '{src}' WHERE list_contains($m, chute_id) GROUP BY ALL
    """, {"m": models}).fetchnumpy()
    return t1 - t0, models, intervals, counts


def active_matrix(intervals, models, span: float, cell: float) -> np.ndarray:
    """模型 x 格 的布林矩陣：這一格內模型有任何時間在忙碌就算活躍。"""
    n = int(np.ceil(span / cell))
    mat = np.zeros((len(models), n), dtype=bool)
    for i, cid in enumerate(models):
        iv = intervals[cid]
        a = np.floor(iv[:, 0] / cell).astype(int)
        b = np.minimum(np.floor(iv[:, 1] / cell).astype(int), n - 1)
        diff = np.zeros(n + 1, dtype=int)
        np.add.at(diff, a, 1)
        np.add.at(diff, b + 1, -1)
        mat[i] = np.cumsum(diff)[:n] > 0
    return mat


def time_weighted_active(intervals, models, span: float, bucket: float):
    """每個時間桶內，同時活躍模型數的時間加權平均（用全部事件精確計算，不是取樣）。"""
    ev_t = np.concatenate([np.concatenate([intervals[c][:, 0], intervals[c][:, 1]]) for c in models])
    ev_d = np.concatenate([np.concatenate([np.ones(len(intervals[c])), -np.ones(len(intervals[c]))]) for c in models])
    order = np.argsort(ev_t, kind="stable")
    ev_t, ev_d = ev_t[order], ev_d[order]
    level = np.cumsum(ev_d)  # 事件 k 之後的活躍數
    # 累積面積：到事件 k 為止 sum(活躍數 x 時間)
    area = np.concatenate([[0.0], np.cumsum(level[:-1] * np.diff(ev_t))])
    edges = np.arange(0, span + bucket, bucket)
    k = np.searchsorted(ev_t, edges, side="right") - 1
    lv = np.where(k >= 0, level[np.maximum(k, 0)], 0)
    f = np.where(k >= 0, area[np.maximum(k, 0)] + lv * (edges - ev_t[np.maximum(k, 0)]), 0)
    return np.diff(f) / bucket, ev_t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--top", type=int, default=50, help="只看請求數前 N 名的模型")
    ap.add_argument("--heat-start-h", type=float, default=32, help="熱圖從第幾小時開始（預設第 2 天 08:00）")
    args = ap.parse_args()

    src = (DATA / f"requests-{args.shard:05d}.parquet").as_posix()
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"memory_limit": "3GB", "threads": 4})
    total_req, total_models = con.execute(f"SELECT count(*), count(DISTINCT chute_id) FROM '{src}'").fetchone()
    span, models, intervals, counts = busy_intervals(con, src, args.top)
    hours = span / 3600
    top_req = int(len(counts["n"]) and counts["n"].sum())

    names = {}
    mfile = DATA / "chute_models.parquet"
    if mfile.exists():
        cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM '{mfile.as_posix()}'").fetchall()]
        name_col = next((c for c in cols if "name" in c.lower()), None)
        if name_col and "chute_id" in cols:
            names = dict(con.execute(f"SELECT chute_id, {name_col} FROM '{mfile.as_posix()}'").fetchall())
    label = lambda cid: str(names.get(cid) or cid[:8]).split("/")[-1][:28]  # noqa: E731

    # ---------- 指標 ----------
    n = len(models)
    active_count, change_times = time_weighted_active(intervals, models, span, 3600)
    frac_hourly = active_count / n
    changes_per_hour = np.bincount((change_times // 3600).astype(int), minlength=len(frac_hourly))[: len(frac_hourly)]
    changes_by_gap = {}
    for g in GAPS:
        merged = {c: merge_gaps(intervals[c], g) for c in models}
        ts = np.concatenate([merged[c].ravel() for c in models])
        changes_by_gap[g] = np.bincount((ts // 3600).astype(int), minlength=len(frac_hourly))[: int(hours)]
    busy = np.array([(intervals[c][:, 1] - intervals[c][:, 0]).sum() for c in models])
    idle_frac = 1 - busy / span
    full_hours = slice(0, int(hours))  # 最後不滿 1 小時的桶不列入
    summary = {
        "資料": f"Chutes trace 第 {args.shard} 個檔案（harvardMadsys/chutes_metadata，CC BY 4.0）",
        "時間長度_小時": round(hours, 1),
        "請求總數": int(total_req),
        "模型總數": int(total_models),
        "分析的模型數_前N名": n,
        "前N名占全部請求比例": round(top_req / total_req, 3),
        "同時活躍比例_平均": round(float(frac_hourly[full_hours].mean()), 3),
        "同時活躍比例_每小時最低_最高": [round(float(frac_hourly[full_hours].min()), 3),
                                round(float(frac_hourly[full_hours].max()), 3)],
        "活躍組合每小時變化次數_中位數": int(np.median(changes_per_hour[full_hours])),
        "活躍組合每小時變化次數_最低_最高": [int(changes_per_hour[full_hours].min()),
                                  int(changes_per_hour[full_hours].max())],
        "活躍組合每小時變化次數_中位數_依最短閒置秒數": {
            str(g): int(np.median(changes_by_gap[g])) for g in GAPS},
        "模型閒置比例_平均": round(float(idle_frac.mean()), 3),
        "閒置超過70%的模型比例": round(float((idle_frac > 0.7).mean()), 3),
        "論文對照": "同時活躍 23%-50%；活躍組合每小時變化 54-766 次；Novita 模型平均閒置超過 70%",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---------- 圖 1：6 小時活躍熱圖（對應論文圖 1a） ----------
    mat = active_matrix(intervals, models, span, CELL_S)
    c0 = int(args.heat_start_h * 3600 / CELL_S)
    c1 = min(c0 + 6 * 3600 // CELL_S, mat.shape[1])
    win = mat[:, c0:c1]
    order = np.lexsort((-win.sum(1), np.argmax(win, 1) + (~win.any(1)) * 10**6))
    rate = np.zeros_like(win, dtype=float)
    idx = {c: i for i, c in enumerate(models)}
    for cid, cell, k in zip(counts["chute_id"], counts["cell"], counts["n"]):
        if c0 <= cell < c1:
            rate[idx[cid], cell - c0] = k
    shown = np.where(win, np.log10(rate + 1) + 0.6, 0)[order]

    fig, ax = plt.subplots(figsize=(10, 7.5))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#f3f2ee", "#cfe0f5", BLUE, "#123a6b"])
    ax.imshow(shown, aspect="auto", cmap=cmap, interpolation="nearest")
    xt = np.arange(0, c1 - c0 + 1, 3600 // CELL_S)
    ax.set_xticks(xt - 0.5, [f"第 {int((args.heat_start_h * 3600 + x * CELL_S) // 3600)} 小時" for x in xt])
    ax.set_yticks(range(n), [label(models[i]) for i in order], fontsize=6.5)
    ax.set_title(f"同一時間只有一小群模型在處理請求（前 {n} 名模型，6 小時，每格 3 分鐘）", loc="left")
    ax.set_xlabel("灰色＝閒置；藍色＝至少有一個請求在處理，顏色越深這 3 分鐘的請求越多")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_active_heatmap.png")
    plt.close(fig)

    # ---------- 圖 2：同時活躍比例隨時間（對照論文 23% 到 50%） ----------
    fig, ax = plt.subplots(figsize=(10, 3.6))
    hx = np.arange(len(frac_hourly))[full_hours]
    ax.axhspan(0.23, 0.50, color="#efede7", zorder=0)
    ax.text(hx[-1], 0.24, "灰底＝論文四份資料的平均範圍 23%–50%", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.plot(hx, frac_hourly[full_hours], color=BLUE, lw=2)
    low = int(np.argmin(frac_hourly[full_hours]))
    if frac_hourly[low] < 0.15:
        ax.annotate(f"第 {low // 24} 天 {low % 24} 時只剩 {frac_hourly[low]:.0%}，\n疑似平台中斷或資料缺口",
                    xy=(low, frac_hourly[low]), xytext=(low + 12, 0.08), color=INK2, fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1})
    mean = summary["同時活躍比例_平均"]
    ax.axhline(mean, color=INK2, lw=1, ls="--")
    ax.text(0, mean + 0.015, f"平均 {mean:.0%}", color=INK2, fontsize=9)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks(range(0, len(hx) + 1, 48), [str(d) for d in range(0, len(hx) // 24 + 1, 2)])
    ax.set_xlabel("第幾天（時間戳記經過平移，只保留相對時間）")
    ax.grid(axis="y", color=GRID)
    ax.set_title(f"同時在處理請求的模型比例（每小時平均，前 {n} 名模型）", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_active_fraction.png")
    plt.close(fig)

    # ---------- 圖 3：活躍組合變化次數、閒置比例 ----------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    med = [np.median(changes_by_gap[g]) for g in GAPS]
    xs = np.arange(len(GAPS))
    a1.axhspan(54, 766, color="#efede7", zorder=0)
    a1.text(0, 700, "灰底＝論文 54–766 次", ha="left", va="top", color=INK2, fontsize=9)
    a1.plot(xs, med, color=BLUE, lw=2, marker="o", ms=6)
    for xv, m in zip(xs, med):
        a1.text(xv, m * 1.25, f"{m:,.0f}", ha="center", color=INK, fontsize=9)
    a1.set_yscale("log")
    a1.set_ylim(10, max(med) * 3)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a1.set_xticks(xs, ["精確", "1 秒", "10 秒", "1 分", "5 分"])
    a1.set_title("活躍組合每小時變化幾次（中位數）", loc="left")
    a1.set_xlabel("模型至少要閒置多久才算「閒置」")
    a1.set_ylabel("每小時變化次數（對數刻度）")
    srt = np.sort(idle_frac)
    a2.step(srt, np.arange(1, n + 1) / n, where="post", color=ORANGE, lw=2)
    a2.axvline(0.7, color=INK2, lw=1, ls="--")
    a2.text(0.69, 0.05, "閒置 70%", ha="right", color=INK2, fontsize=9)
    a2.set_title("每個模型有多少時間在閒置", loc="left")
    a2.set_xlabel(f"閒置時間比例（平均 {idle_frac.mean():.0%}）")
    a2.set_ylabel("累積模型比例")
    for a in (a2,):
        a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for a in (a1, a2):
        a.grid(axis="y", color=GRID)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_changes_idle.png")
    plt.close(fig)
    print(f"圖已輸出到 {OUT}")


if __name__ == "__main__":
    main()
