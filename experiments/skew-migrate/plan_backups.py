#!/usr/bin/env python3
"""決定 skew-migrate 的備份放哪（#176），不用 GPU。

做法同 experiments/oversub-migrate/plan_backups.py：照 router 離線跑 Algorithm 1，每 10 秒用最近 30 秒的 token 流量重新放置，
1、2、4、8 倍速各跑一遍整段 traces/real-8gpu.jsonl，數它建議搬幾次。只看排程的建議，不模擬排隊，所以次數只是估計。
差別在初始放置：照請求量由多到少依序填卡（見 models.yaml），熱門的 7B 集中在卡 0、1。
每卡只放 1 份備份（理由同 oversub-migrate/migrate.yaml：睡著的備份也佔約 2 GB），一份一份挑讓門檻 0.003 時搬最多次的。

結論（2026-11-28 跑的結果）：
1. 集中放置每卡 token 量約 25.5 萬、14.4 萬、7.9 萬、6.5 萬；但不限卡時建議搬的次數跟平均放置幾乎一樣（1 倍速 196 vs 188 次），
   7B 被建議搬的也差不多（1 倍速 18 vs 16 次），而且分散在不同模型，每個只搬一兩次
2. 照 #146 的挑法（讓次數最多），4 份全部挑到 3B（small-6 → 卡 0、small-4 → 卡 1、small-2 → 卡 2、small-1 → 卡 3），
   搬約 57、33、18、14 次，都是冷門 3B 來回跳，熱門 7B 一次都不搬：每張卡都已經有 2 個 7B，7B 搬去哪都變 3 個
3. 改放最熱的 large-0 → 卡 2、large-1 → 卡 3（成員選定，見 migrate.yaml）：large-1 一開始從卡 0 搬到卡 3 就留在那裡，
   每輪只搬約 1 次。這正是「把擠的卡分散開」的那一步，所以實驗看的是搬完之後 large-0、large-1 的達標比例，不是次數

用法：python3 experiments/skew-migrate/plan_backups.py
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from router.__main__ import MODEL_TABLE  # noqa: E402
from scheduler import GPU, Model, place_models  # noqa: E402

GiB = 1024 ** 3
SPEEDS = (1, 2, 4, 8)
THRESHOLD = 0.003
NAMES = [f"large-{i}" for i in range(8)] + [f"small-{i}" for i in range(8)]
HF = {n: "Qwen/Qwen2.5-7B-Instruct" if n.startswith("large") else "Qwen/Qwen2.5-3B-Instruct" for n in NAMES}
# 集中放置（本實驗）：第 g 張卡放 large-2g、large-2g+1、small-2g、small-2g+1
SKEW = {n: int(n.split("-")[1]) // 2 for n in NAMES}
# 平均放置（#146 對照）：第 g 張卡放 large-g、small-g、large-(7-g)、small-(7-g)
EVEN = {n: min(int(n.split("-")[1]), 7 - int(n.split("-")[1])) for n in NAMES}
GPUS = [GPU(g, 32 * GiB, 4 * GiB) for g in range(4)]  # 跟 router/policies.py 的 make_policy 相同
ROWS = [json.loads(line) for line in (ROOT / "traces/real-8gpu.jsonl").read_text(encoding="utf-8").splitlines()]


def moves(home: dict[str, int], speed: int, backups: dict[str, int] | None = None,
          threshold: float = THRESHOLD) -> collections.Counter:
    """回傳 (模型, 原卡, 新卡) → 次數。給 backups 時照 router：只能放原卡或備份卡，搬過去後兩邊對調。"""
    cur, backup = dict(home), dict(backups or {})
    out = collections.Counter()
    for step in range(1, int(600 / speed / 10) + 1):
        t = step * 10
        tokens = collections.Counter()
        for r in ROWS:
            if t - 30 <= r["arrival_s"] / speed <= t:
                tokens[r["model"]] += r["prompt_tokens"] + r["max_tokens"]
        models = []
        for n in NAMES:
            weight, kv, _ = MODEL_TABLE[HF[n]]
            allowed = None if backups is None else (cur[n],) + ((backup[n],) if n in backup else ())
            models.append(Model(n, weight, tokens[n] / 30, kv, 0.1, cur[n], allowed_gpus=allowed))
        for name, src, dst in place_models(models, GPUS, migration_threshold=threshold).migrations:
            if backups is not None and backup.get(name) != dst:
                continue
            out[(name, src, dst)] += 1
            cur[name] = dst
            if backups is not None:
                backup[name] = src
    return out


def totals(home: dict[str, int], backups: dict[str, int] | None) -> list[int]:
    return [sum(moves(home, s, backups).values()) for s in SPEEDS]


def main() -> None:
    load = collections.Counter()
    for r in ROWS:
        load[SKEW[r["model"]]] += r["prompt_tokens"] + r["max_tokens"]
    print("集中放置每張卡的 token 量：" + "、".join(f"卡 {g} {load[g]}" for g in range(4)))
    print(f"不限卡、門檻 {THRESHOLD}，建議搬移次數（1、2、4、8 倍速）")
    print(f"  平均放置：{totals(EVEN, None)}")
    print(f"  集中放置：{totals(SKEW, None)}")

    print("一份一份挑備份（每卡最多一份）")
    chosen: dict[str, int] = {}
    for _ in range(4):
        free = [c for c in range(4) if c not in chosen.values()]
        best = max(((sum(totals(SKEW, {**chosen, m: c})), m, c) for m in NAMES if m not in chosen
                    for c in free if c != SKEW[m]), key=lambda x: x[0])
        chosen[best[1]] = best[2]
        print(f"  {best[1]}（原本在卡 {SKEW[best[1]]}）→ 卡 {best[2]}：{totals(SKEW, chosen)}")
    print("最後每次搬移（1 倍速）：")
    for (n, s, d), k in sorted(moves(SKEW, 1, chosen).items()):
        print(f"  {n} 卡 {s} → 卡 {d}：{k} 次")


if __name__ == "__main__":
    main()
