#!/usr/bin/env python3
"""從 Hugging Face 抽樣 Chutes 公開流量，只下載分析需要的欄位。

資料：harvardMadsys/chutes_metadata（CC BY 4.0），一年 61 億筆請求，切成 45 個 parquet 檔，
每檔約 2 GB、依開始時間排序，所以一個檔案就是連續的一段時間（約 8 天）。
這支程式只讀 chute_id（模型）、started_at、completed_at 三欄，存成本機 parquet，
另外下載 chute_models（模型名稱對照表）。

用法：
  python traces/chutes/fetch.py            # 預設抓第 0 個檔案
  python traces/chutes/fetch.py --shard 22 # 抓年中的一段
  python traces/chutes/fetch.py --tokens   # 另外抓 API 種類與輸入、輸出 token 數，給 make_trace.py 做重播用的流量檔（#171）

需要 duckdb（pip install duckdb）。輸出在 traces/chutes/data/，不進 repo。
"""
import argparse
import time
from pathlib import Path

import duckdb

HF = "hf://datasets/harvardMadsys/chutes_metadata/data"
DATA = Path(__file__).resolve().parent / "data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, default=0, help="第幾個檔案（0 到 44）")
    ap.add_argument("--tokens", action="store_true",
                    help="多抓 function_name、it（輸入 token）、ot（輸出 token），存成 requests-<檔號>-tokens.parquet")
    args = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    suffix, columns = ("-tokens", "chute_id, function_name, started_at, it, ot") if args.tokens else         ("", "chute_id, started_at, completed_at")
    out = DATA / f"requests-{args.shard:05d}{suffix}.parquet"
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")

    t = time.time()
    src = f"{HF}/trace/train-{args.shard:05d}-of-00045.parquet"
    con.execute(f"""
        COPY (SELECT {columns} FROM '{src}')
        TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
    print(f"{out.name}：{n:,} 筆請求，{out.stat().st_size / 1e6:.0f} MB，花 {time.time() - t:.0f} 秒")

    models = DATA / "chute_models.parquet"
    if not models.exists():
        con.execute(f"COPY (SELECT * FROM '{HF}/chute_models.parquet') TO '{models.as_posix()}' (FORMAT parquet)")
        print(f"{models.name}：模型名稱對照表")


if __name__ == "__main__":
    main()
