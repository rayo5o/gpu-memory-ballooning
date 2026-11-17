import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap  # noqa: E402


def test_percentile_interpolates():
    assert bootstrap.percentile([0.0, 1.0, 2.0, 3.0], 0.5) == pytest.approx(1.5)
    assert bootstrap.percentile([0.0, 1.0, 2.0, 3.0], 0.0) == 0.0
    assert bootstrap.percentile([0.0, 1.0, 2.0, 3.0], 1.0) == 3.0
    assert bootstrap.percentile([5.0], 0.975) == 5.0


def test_per_request_met_averages_rounds():
    runs = [{"a": 1.0, "b": None, "c": 3.0}, {"a": 2.5, "b": 0.5, "c": 1.0}]
    # 剛好 2 秒算達標；沒有回應（None）算沒達標
    assert bootstrap.per_request_met(runs, 2.0) == {"a": 0.5, "b": 0.5, "c": 0.5}
    assert bootstrap.per_request_met([{"a": 2.0}], 2.0) == {"a": 1.0}


def test_per_request_met_rejects_different_requests():
    with pytest.raises(ValueError):
        bootstrap.per_request_met([{"a": 1.0}, {"b": 1.0}], 2.0)


def test_paired_requires_same_requests():
    assert bootstrap.paired({"a": 1.0, "b": 0.0}, {"a": 0.5, "b": 0.5}) == {"a": 0.5, "b": -0.5}
    with pytest.raises(ValueError):
        bootstrap.paired({"a": 1.0}, {"b": 1.0})


def test_constant_values_give_zero_width():
    values = [0.25] * 50
    assert bootstrap.iid_interval(values, reps=200, rng=random.Random(1)) == pytest.approx((0.25, 0.25))
    blocks = [i // 10 for i in range(50)]
    assert bootstrap.block_interval(values, blocks, reps=200, rng=random.Random(1)) == pytest.approx((0.25, 0.25))


def test_iid_interval_matches_normal_approximation():
    # 一半 1、一半 0，共 400 筆：平均的標準誤是 0.5 / 20 = 0.025，95% 區間約 0.5 ± 0.049
    values = [1.0] * 200 + [0.0] * 200
    low, high = bootstrap.iid_interval(values, reps=4000, rng=random.Random(7))
    assert low == pytest.approx(0.451, abs=0.01)
    assert high == pytest.approx(0.549, abs=0.01)


def test_iid_interval_without_binomialvariate():
    # Python 3.12 以前沒有 binomialvariate，改逐筆抽，區間要一樣
    class OldRandom(random.Random):
        binomialvariate = None

    values = [1.0] * 200 + [0.0] * 200
    low, high = bootstrap.iid_interval(values, reps=2000, rng=OldRandom(7))
    assert low == pytest.approx(0.451, abs=0.01)
    assert high == pytest.approx(0.549, abs=0.01)


def test_iid_interval_handles_many_kinds_and_negatives():
    # 3 輪相減的 7 種值（−1 到 1），平均 0，區間要包住 0 而且對稱
    values = [k / 3 for k in range(-3, 4)] * 100
    low, high = bootstrap.iid_interval(values, reps=3000, rng=random.Random(3))
    assert low < 0 < high
    assert low == pytest.approx(-high, abs=0.01)


def test_block_interval_is_wider_when_requests_move_together():
    # 前半段全部達標、後半段全部沒達標：同一段時間的請求一起變動，逐筆抽會低估不確定性
    values = [1.0] * 200 + [0.0] * 200
    blocks = [i // 40 for i in range(400)]  # 10 塊，每塊裡面都一樣
    iid = bootstrap.iid_interval(values, reps=2000, rng=random.Random(3))
    block = bootstrap.block_interval(values, blocks, reps=2000, rng=random.Random(3))
    assert block[1] - block[0] > 2 * (iid[1] - iid[0])


def test_same_seed_same_interval():
    values = [1.0, 0.0, 0.5, 1.0, 0.0] * 30
    a = bootstrap.iid_interval(values, reps=500, rng=random.Random("167:x"))
    b = bootstrap.iid_interval(values, reps=500, rng=random.Random("167:x"))
    assert a == b


def test_verdict():
    assert bootstrap.verdict((0.1, 0.5), (0.05, 0.6)) == "有差"
    assert bootstrap.verdict((-0.5, -0.1), (-0.6, -0.05)) == "有差"
    assert bootstrap.verdict((-0.1, 0.5), (-0.2, 0.6)) == "不能說有差"
    assert bootstrap.verdict((0.1, 0.5), (-0.2, 0.6)) == "不確定"
    # 端點剛好是 0 算包含 0
    assert bootstrap.verdict((0.0, 0.5), (0.0, 0.6)) == "不能說有差"


def test_signed_uses_full_width_minus():
    assert bootstrap.signed(-0.005) == "−0.5"
    assert bootstrap.signed(0.008) == "+0.8"
    assert bootstrap.signed(-0.0001) == "0.0"


def write_result(root: Path, name: str, modes: dict[str, list[list[float | None]]]) -> None:
    """modes：{做法: [每輪每個請求的 TTFT]}，全部寫成 1 倍速；流量檔 4 個請求，每 30 秒一個。"""
    d = root / name
    d.mkdir()
    (d / "trace.jsonl").write_text("".join(json.dumps({"request_id": f"r{i}", "arrival_s": 30.0 * i}) + "\n"
                                           for i in range(4)), encoding="utf-8")
    for mode, rounds in modes.items():
        for rnd, ttfts in enumerate(rounds, 1):
            run = d / f"{mode}-{rnd}" / "scale-1"
            run.mkdir(parents=True)
            rows = [{"request_id": f"r{i}", "status": "ok" if t is not None else "http_error",
                     "ttft_from_arrival_s": t} for i, t in enumerate(ttfts)]
            (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_analyze_end_to_end(tmp_path):
    write_result(tmp_path, "exp", {
        "good": [[0.1, 0.1, 0.1, 5.0], [0.1, 0.1, 0.1, 0.1]],   # 達標 3/4、4/4
        "bad": [[0.1, None, 5.0, 5.0], [0.1, 0.1, 5.0, 5.0]],   # 達標 1/4、2/4
    })
    comps = (bootstrap.Comparison("t", "good 對 bad", bootstrap.Side("exp", "good"), bootstrap.Side("exp", "bad"), (1,)),)
    diffs, methods = bootstrap.analyze(tmp_path, comps, reps=300, seed=1)
    # 兩輪平均：good 7/8、bad 3/8，差 0.5
    assert diffs[0]["estimate"] == pytest.approx(0.5)
    assert diffs[0]["requests"] == 4
    lo, hi = diffs[0]["iid"]
    assert lo <= 0.5 <= hi
    good = next(m for m in methods if m["mode"] == "good")
    assert good["estimate"] == pytest.approx(7 / 8)
    assert (good["round_low"], good["round_high"]) == (0.75, 1.0)
    assert bootstrap.markdown(diffs).splitlines()[2].startswith("| good 對 bad | 1 倍 | +50.0 |")


def test_analyze_rejects_missing_speed(tmp_path):
    write_result(tmp_path, "exp", {"good": [[0.1, 0.1, 0.1, 0.1]], "bad": [[0.1, 0.1, 0.1, 0.1]]})
    comps = (bootstrap.Comparison("t", "x", bootstrap.Side("exp", "good"), bootstrap.Side("exp", "bad"), (8,)),)
    with pytest.raises(ValueError):
        bootstrap.analyze(tmp_path, comps, reps=10)
