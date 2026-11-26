import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chutes_trace  # noqa: E402

HERE = Path(__file__).resolve().parent


def test_pick_window_takes_median_and_earliest_on_tie():
    assert chutes_trace.pick_window({1: 10, 2: 30, 3: 20}) == 3
    # 偶數個取較小的那個
    assert chutes_trace.pick_window({1: 10, 2: 40, 3: 20, 4: 30}) == 3
    # 一樣多時取較早的
    assert chutes_trace.pick_window({5: 20, 2: 20, 9: 20}) == 5


def test_sample_is_seeded_sorted_and_keeps_small_inputs():
    rows = [(float(i), "m", 10, 10) for i in range(100)]
    a = chutes_trace.sample(rows, 10, seed=1)
    assert a == sorted(a) and len(a) == 10 and len(set(a)) == 10
    assert chutes_trace.sample(rows, 10, seed=1) == a  # 同樣種子同樣結果
    assert chutes_trace.sample(rows[:3], 10) == rows[:3]


def test_to_trace_maps_by_rank_and_caps_tokens():
    rows = ([(0.5, "a", 5000, 3, )] + [(1.0 + i, "a", 20, 7) for i in range(3)]
            + [(2.0, "b", 10, 2000), (3.0, "b", 0.4, 0)] + [(4.0, "c", 8, 8), (5.0, "c", 1500, 1500)])
    out, mapping = chutes_trace.to_trace(sorted(rows), gpus=2)
    # a 4 個、b、c 各 2 個（一樣多照 id 排）：前 2 名 large-0、large-1，接下來倒著給 small-1、small-0
    assert mapping == {"a": "large-0", "b": "large-1", "c": "small-1"}
    first = out[0]
    assert first["prompt_tokens"] == 1024 and first["max_tokens"] == 3
    assert first["prompt"] == "Hello " * 1024
    b = [r for r in out if r["model"] == "large-1"]
    # 輸出不截到 1,024，只受「輸入加輸出 2,000」限制
    assert b[0]["max_tokens"] == 1990
    c = [r for r in out if r["model"] == "small-1"]
    assert c[1]["prompt_tokens"] == 1024 and c[1]["max_tokens"] == 976
    # 不到 1 個 token 的也至少給 1 個
    assert b[1]["prompt_tokens"] == 1 and b[1]["max_tokens"] == 1
    assert [r["request_id"] for r in out] == [str(i) for i in range(1, len(out) + 1)]
    assert all(r["prompt_tokens"] + r["max_tokens"] <= 2000 for r in out)


def test_chutes_trace_file_matches_replay_format():
    path = HERE / "chutes-4gpu.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ref = json.loads((HERE / "real-4gpu.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert len(rows) == 1112
    assert all(set(r) == set(ref) for r in rows)
    assert {r["model"] for r in rows} == {f"large-{g}" for g in range(4)} | {f"small-{g}" for g in range(4)}
    arrivals = [r["arrival_s"] for r in rows]
    assert arrivals == sorted(arrivals) and 0 <= arrivals[0] and arrivals[-1] < 600
    assert all(r["prompt"].split() == ["Hello"] * r["prompt_tokens"] for r in rows)
    # 對話模板多 30 個 token，加起來要放得進 max_model_len 2048
    assert all(1 <= r["prompt_tokens"] <= 1024 and r["max_tokens"] >= 1 for r in rows)
    assert all(r["prompt_tokens"] + r["max_tokens"] + 30 <= 2048 for r in rows)
    # 排名規則：large-0 請求最多，small-0 最少
    counts = {m: sum(1 for r in rows if r["model"] == m) for m in chutes_trace.model_names(4)}
    assert list(counts.values()) == sorted(counts.values(), reverse=True)
