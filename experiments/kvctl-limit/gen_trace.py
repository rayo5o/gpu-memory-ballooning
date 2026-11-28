#!/usr/bin/env python3
"""產生 kvctl-limit 用的流量檔（replay 的 JSONL 格式，見 replay/README.md）。

A、B 兩個模型各自以固定速率送請求（到達間隔是指數分布，平均每秒 --rate 個），持續 DURATION 秒。
每個請求的開頭是不重複的亂數字詞，避免 vLLM 的前綴快取讓兩個請求共用記憶體；長度約 2000 個字詞，
輸出固定 1024 個 token（搭配 replay --ignore-eos）。請求長是為了讓 A、B 加起來真的會搶記憶體。
亂數種子固定，每一輪送的請求完全一樣。
用法：python3 gen_trace.py <輸出檔> [--rate 6] [--duration 180] [--words 2000] [--max-tokens 1024]
"""
import argparse
import json
import random

WORDS = ("time year people way day man thing woman life child world school state family student group "
         "country problem hand part place case week company system program question work government number "
         "night point home water room mother area money story fact month lot right study book eye job word "
         "business issue side kind head house service friend father power hour game line end member law car "
         "city community name president team minute idea kid body information back parent face others level "
         "office door health person art war history party result change morning reason research girl guy "
         "moment air teacher force education").split()

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--rate", type=float, default=6)
p.add_argument("--duration", type=float, default=180)
p.add_argument("--words", type=int, default=2000)
p.add_argument("--max-tokens", type=int, default=1024)
p.add_argument("--seed", type=int, default=175)
args = p.parse_args()

rng = random.Random(args.seed)
rows = []
for model in ("A", "B"):
    t, i = rng.expovariate(args.rate), 0
    while t < args.duration:
        prompt = " ".join(rng.choice(WORDS) for _ in range(args.words))
        rows.append({"schema_version": 1, "request_id": f"{model}-{i:05d}", "model": model,
                     "arrival_s": round(t, 4), "prompt": f"Request {model}-{i}. Continue this text: {prompt}",
                     "max_tokens": args.max_tokens})
        t += rng.expovariate(args.rate)
        i += 1
rows.sort(key=lambda r: r["arrival_s"])
with open(args.out, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
counts = {m: sum(r["model"] == m for r in rows) for m in ("A", "B")}
print(f"已產生 {args.out}：A {counts['A']} 個、B {counts['B']} 個請求")
