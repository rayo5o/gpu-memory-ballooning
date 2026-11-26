#!/usr/bin/env python3
"""用 Chutes 公開流量做第二份重播流量檔（#171），格式跟 real-4gpu.jsonl 相同（見 replay/README.md）。

real-4gpu.jsonl 來自作者的 real_trace.pkl，所有主實驗都重播它。這支程式從 Chutes 第 0 個檔案做一份同樣規模的：

1. 只留對話、補全類的請求（function_name 見 FUNCTIONS），輸入、輸出都至少 1 個 token
2. 從檔案開頭切成連續的 600 秒窗口，每個窗口取請求最多的 8 個模型，算這 8 個模型的請求數；
   頭尾不完整的窗口不算。選這個數字落在中位數的窗口，代表「平常的 10 分鐘」，不挑特別忙或特別閒的
3. Chutes 一個窗口的前 8 名有好幾萬個請求，2 張卡消化不了，所以固定種子隨機抽出 N 個（預設 1,112，跟 real-4gpu.jsonl 相同）。
   每個請求被抽中的機會一樣，各模型的請求比例、什麼時候忙什麼時候閒都照原樣縮小
4. 模型照抽樣後的請求數排名，跟 scale_trace.py 同樣的規則對應：前 4 名 large-0 到 large-3，接下來 4 名倒著給 small-3 到 small-0
5. 輸入、輸出 token 數照 Chutes 記錄，輸入最多 1,024（作者流量的上限也接近 1,024），輸入加輸出最多 2,000：
   重播走 chat API，Qwen 的對話模板固定多 30 個 token（#110 每個請求都是），加起來才放得進 max_model_len 2048。
   prompt 跟作者流量一樣是「Hello 」重複 prompt_tokens 次，router 用字數估 token 數的做法才適用

用法（要先 pip install duckdb，並用 python traces/chutes/fetch.py --tokens 下載第 0 個檔案的四個欄位，約 1 GB）：
  python3 traces/chutes_trace.py                 # 寫出 traces/chutes-4gpu.jsonl，印出窗口、對應表與統計
  python3 traces/chutes_trace.py --requests 1380 --gpus 4 --out traces/chutes-8gpu.jsonl
"""
import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "chutes" / "data"

WINDOW_S = 600.0
FUNCTIONS = ("chat", "chat_stream", "completion", "completion_stream")  # 對話、補全類；其他（例如 embedding）不算
MAX_TOKENS = 1024  # 輸入最多幾個 token
MAX_TOTAL = 2000  # 輸入加輸出最多幾個 token：2048 扣掉對話模板的 30 個，再留 18 個餘裕
SEED = 171
REQUESTS = 1112  # real-4gpu.jsonl 的請求數


def model_names(gpus: int) -> list[str]:
    """依排名排好的我們的模型名稱，跟 scale_trace.py 相同。"""
    return [f"large-{g}" for g in range(gpus)] + [f"small-{g}" for g in reversed(range(gpus))]


def pick_window(totals: dict[int, int]) -> int:
    """totals 是 {窗口編號: 前 8 名的請求數}，回傳請求數在中位數的窗口；偶數個時取較小的那個，一樣多時取較早的。"""
    ranked = sorted(totals, key=lambda w: (totals[w], w))
    return ranked[(len(ranked) - 1) // 2]


def sample(rows: list[tuple], n: int, seed: int = SEED) -> list[tuple]:
    """rows 是 (到達秒數, chute_id, 輸入 token, 輸出 token)，抽出 n 個再照時間排；不夠 n 個就全部保留。"""
    picked = random.Random(seed).sample(rows, n) if len(rows) > n else list(rows)
    return sorted(picked)


def to_trace(rows: list[tuple], gpus: int, max_tokens: int = MAX_TOKENS,
             max_total: int = MAX_TOTAL) -> tuple[list[dict], dict[str, str]]:
    """rows 是 sample 的結果（到達秒數從窗口開頭算）。回傳 (JSONL 的每一列, {chute_id: 我們的模型})。"""
    counts = Counter(r[1] for r in rows)
    ranked = sorted(counts, key=lambda m: (-counts[m], m))  # 一樣多時照 id 排，結果才固定
    mapping = dict(zip(ranked, model_names(gpus)))
    out = []
    for t, chute, it, ot in rows:
        if chute not in mapping:
            continue
        prompt_tokens = max(1, min(int(it), max_tokens))
        out.append({
            "schema_version": 1,
            "request_id": str(len(out) + 1),
            "model": mapping[chute],
            "arrival_s": round(t, 6),
            "prompt": "Hello " * prompt_tokens,
            "max_tokens": max(1, min(int(ot), max_total - prompt_tokens)),
            "prompt_tokens": prompt_tokens,
        })
    return out, mapping


def load_window(parquet: Path, top: int) -> tuple[int, float, dict[int, int], list[tuple]]:
    """用 duckdb 算每個窗口前 top 名的請求數、選窗口，回傳 (窗口編號, 窗口開始的絕對秒數, 各窗口請求數, 窗口內前 top 名的請求)。"""
    import duckdb  # 只有真的做流量檔才需要；CI 只測上面的函式

    con = duckdb.connect()
    funcs = ", ".join(f"'{f}'" for f in FUNCTIONS)
    con.execute(f"""
        CREATE TEMP VIEW req AS
        SELECT chute_id, epoch(started_at) AS t, it, ot FROM '{parquet.as_posix()}'
        WHERE function_name IN ({funcs}) AND it >= 1 AND ot >= 1
    """)
    t0, t1 = con.execute("SELECT min(t), max(t) FROM req").fetchone()
    last = int((t1 - t0) // WINDOW_S)  # 最後一個窗口不完整
    totals = dict(con.execute(f"""
        WITH per AS (
            SELECT CAST(floor((t - {t0}) / {WINDOW_S}) AS BIGINT) AS w, chute_id, count(*) AS n FROM req GROUP BY ALL
        ), ranked AS (
            SELECT w, n, row_number() OVER (PARTITION BY w ORDER BY n DESC, chute_id) AS k FROM per
        )
        SELECT w, sum(n) FROM ranked WHERE k <= {top} AND w BETWEEN 1 AND {last - 1} GROUP BY w
    """).fetchall())
    window = pick_window(totals)
    start = t0 + window * WINDOW_S
    rows = con.execute(f"""
        WITH win AS (SELECT * FROM req WHERE t >= {start} AND t < {start + WINDOW_S}),
        top AS (SELECT chute_id FROM win GROUP BY chute_id ORDER BY count(*) DESC, chute_id LIMIT {top})
        SELECT t - {start}, chute_id, it, ot FROM win WHERE chute_id IN (SELECT chute_id FROM top)
        ORDER BY t, chute_id
    """).fetchall()
    return window, start, totals, [tuple(r) for r in rows]


def model_titles(path: Path, chutes: list[str]) -> dict[str, str]:
    """chute_id 對應的模型名稱（fetch.py 下載的 chute_models.parquet）；查不到就用 id。"""
    if not path.exists():
        return {}
    import duckdb

    cur = duckdb.connect().execute(
        f"SELECT * FROM '{path.as_posix()}' WHERE chute_id IN ({', '.join('?' * len(chutes))})", chutes)
    cols = [d[0] for d in cur.description]
    col = next((c for c in ("name", "model_name", "model") if c in cols), None)
    if col is None:
        return {}
    return {r[cols.index("chute_id")]: r[cols.index(col)] for r in cur.fetchall()}


def describe(rows: list[dict]) -> str:
    """請求數、各模型請求數、token 數的統計，印出來寫進 traces/README.md 用。"""
    p = sorted(r["prompt_tokens"] for r in rows)
    o = sorted(r["max_tokens"] for r in rows)

    def q(v):
        return "、".join(str(v[int((len(v) - 1) * x)]) for x in (0.1, 0.5, 0.9)) + f"，最大 {v[-1]}"

    counts = Counter(r["model"] for r in rows)
    return "\n".join([
        f"{len(rows)} 個請求，平均每秒 {len(rows) / WINDOW_S:.1f} 個",
        "各模型：" + "、".join(f"{m} {counts[m]}" for m in sorted(counts, key=lambda m: -counts[m])),
        f"輸入 token：平均 {statistics.mean(p):.0f}，第 10、50、90 百分位 {q(p)}，合計 {sum(p):,}",
        f"輸出 token：平均 {statistics.mean(o):.0f}，第 10、50、90 百分位 {q(o)}，合計 {sum(o):,}",
        f"輸入截到 {MAX_TOKENS} 的請求：{sum(1 for r in rows if r['prompt_tokens'] == MAX_TOKENS)} 個；"
        f"輸入加輸出到 {MAX_TOTAL} 上限的：{sum(1 for r in rows if r['prompt_tokens'] + r['max_tokens'] == MAX_TOTAL)} 個",
    ])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 主控台預設不是 UTF-8
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path, default=DATA / "requests-00000-tokens.parquet")
    ap.add_argument("--gpus", type=int, default=4, help="模型數是 2 × gpus（跟 real-<gpus>gpu.jsonl 同規模）")
    ap.add_argument("--requests", type=int, default=REQUESTS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=HERE / "chutes-4gpu.jsonl")
    args = ap.parse_args()

    window, start, totals, raw = load_window(args.parquet, 2 * args.gpus)
    vals = sorted(totals.values())
    print(f"{len(totals)} 個完整的 600 秒窗口，前 {2 * args.gpus} 名的請求數："
          f"最少 {vals[0]:,}、中位數 {vals[(len(vals) - 1) // 2]:,}、最多 {vals[-1]:,}")
    print(f"選第 {window} 個窗口（檔案開頭後第 {window * WINDOW_S / 3600:.2f} 小時），"
          f"前 {2 * args.gpus} 名共 {len(raw):,} 個請求，抽 {args.requests} 個（{args.requests / len(raw):.2%}）")
    rows, mapping = to_trace(sample(raw, args.requests, args.seed), args.gpus)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"寫出 {args.out}")
    full = Counter(r[1] for r in raw)
    names = model_titles(args.parquet.parent / "chute_models.parquet", list(mapping))
    for chute, name in mapping.items():
        print(f"  {name:<8} ← {names.get(chute, chute)}（窗口內 {full[chute]:,} 個）")
    print(describe(rows))


if __name__ == "__main__":
    main()
