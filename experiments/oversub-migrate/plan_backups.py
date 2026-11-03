#!/usr/bin/env python3
"""決定 migrate.yaml 的備份放哪、run.sbatch 的兩個搬移門檻（#114），不用 GPU。

照 router 的做法離線跑 Algorithm 1：每 10 秒用最近 30 秒的 token 流量重新放置，1、2、4、8 倍速各跑一遍整段 traces/real-8gpu.jsonl，
數它建議搬幾次。只看排程的建議，不模擬請求怎麼排隊，所以次數只是估計：真的跑時手上有請求的模型不會搬。

結論（2026-11-03 跑的結果）：
1. 不限卡、門檻 0：1 倍速 600 秒內建議搬 315 次，絕大多數是請求很少的 3B 在兩張卡之間來回跳
2. 7B 的搬移門檻多大都擋不掉：一張卡扣掉保留後只剩 28 GiB，兩個 7B（各 14.2 GiB）放不下，
   同卡第二個 7B 變忙時原卡對它是「放不下」，非搬不可。這正是超賣時有用的搬移：讓兩個忙的 7B 分開、同時醒著
3. 每卡只放 1 份備份（見 migrate.yaml），一份一份挑讓搬移次數最多的：large-5 → 卡 3、large-4 → 卡 2、large-3 → 卡 1。
   第 4 份給哪個 7B 都不會多搬，改給最常被建議搬的 3B：small-1 → 卡 0，門檻才有東西可擋
4. 門檻 0.003：四種倍速約搬 22、12、7、3 次（幾乎照建議都搬）；門檻 0.1：約 11、5、3、2 次（只剩非搬不可的 7B）

用法：python3 experiments/oversub-migrate/plan_backups.py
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
HOME = {}  # 跟 models.yaml 一樣：第 g 張卡放 large-g、small-g、large-(7-g)、small-(7-g)
for g in range(4):
    for name in (f"large-{g}", f"small-{g}", f"large-{7 - g}", f"small-{7 - g}"):
        HOME[name] = g
HF = {n: "Qwen/Qwen2.5-7B-Instruct" if n.startswith("large") else "Qwen/Qwen2.5-3B-Instruct" for n in HOME}
GPUS = [GPU(g, 32 * GiB, 4 * GiB) for g in range(4)]  # 跟 router/policies.py 的 make_policy 相同
ROWS = [json.loads(line) for line in (ROOT / "traces/real-8gpu.jsonl").read_text(encoding="utf-8").splitlines()]


def moves(speed: int, backups: dict[str, int] | None = None, threshold: float = 0.0) -> collections.Counter:
    """回傳 (模型, 原卡, 新卡) → 次數。給 backups 時照 router：只能放原卡或備份卡，搬過去後兩邊對調。"""
    cur, backup = dict(HOME), dict(backups or {})
    out = collections.Counter()
    for step in range(1, int(600 / speed / 10) + 1):
        t = step * 10
        tokens = collections.Counter()
        for r in ROWS:
            if t - 30 <= r["arrival_s"] / speed <= t:
                tokens[r["model"]] += r["prompt_tokens"] + r["max_tokens"]
        models = []
        for n in HOME:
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


def totals(backups: dict[str, int], threshold: float) -> list[int]:
    return [sum(moves(s, backups, threshold).values()) for s in SPEEDS]


def main() -> None:
    print("不限卡的建議搬移次數（1、2、4、8 倍速；括號內是 7B）")
    for th in (0, 0.003, 0.01, 0.1, 1):
        counts = [moves(s, threshold=th) for s in SPEEDS]
        big = [sum(c for (n, _, _), c in m.items() if n.startswith("large")) for m in counts]
        print(f"  門檻 {th:g}：" + "、".join(f"{sum(m.values())}（{b}）" for m, b in zip(counts, big)))

    print("一份一份挑備份（每卡最多一份，挑讓門檻 0.1 時搬最多次的）")
    chosen: dict[str, int] = {}
    for _ in range(3):
        best = max(((sum(totals({**chosen, m: c}, 0.1)), m, c) for m in HOME if m.startswith("large") and m not in chosen
                    for c in range(4) if c != HOME[m] and c not in chosen.values()), key=lambda x: x[0])
        chosen[best[1]] = best[2]
        print(f"  {best[1]} → 卡 {best[2]}：{totals(chosen, 0.1)}")
    free = ({0, 1, 2, 3} - set(chosen.values())).pop()
    best = max(((sum(totals({**chosen, m: free}, 0.003)), m) for m in HOME
                if m.startswith("small") and HOME[m] != free), key=lambda x: x[0])
    chosen[best[1]] = free
    print(f"  第 4 份給 3B：{best[1]} → 卡 {free}")
    for th in (0.003, 0.1):
        print(f"  門檻 {th:g}：{totals(chosen, th)}")


if __name__ == "__main__":
    main()
