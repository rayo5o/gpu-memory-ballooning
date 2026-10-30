import os
import pickle
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "traces"))
sys.path.insert(0, str(ROOT))
import scale_trace  # noqa: E402
from replay.trace import parse_row  # noqa: E402


def make_pickle(path: Path, adapters: list[str]) -> None:
    """用假的 trace.Request 做一份跟作者格式一樣的 pickle。"""
    mod = types.ModuleType("trace")

    class Request:
        pass

    Request.__module__, Request.__qualname__ = "trace", "Request"
    mod.Request = Request
    saved = sys.modules.get("trace")
    sys.modules["trace"] = mod
    try:
        reqs = []
        for i, a in enumerate(adapters):
            r = Request()
            r.__dict__.update(req_id=i, model_dir="huggyllama/llama-7b", adapter_dir=a, prompt="Hello " * 3,
                              prompt_len=3, output_len=10, req_time=float(len(adapters) - i))
            reqs.append(r)
        path.write_bytes(pickle.dumps([sorted(set(adapters)), reqs]))
    finally:
        if saved is None:
            del sys.modules["trace"]
        else:
            sys.modules["trace"] = saved


def test_keeps_top_models_and_spreads_them(tmp_path):
    # a 最多，接著 b、c、d，e 最少會被捨棄
    adapters = ["a"] * 5 + ["b"] * 4 + ["c"] * 3 + ["d"] * 2 + ["e"]
    make_pickle(tmp_path / "t.pkl", adapters)
    rows, mapping = scale_trace.scale(scale_trace.load_pickle(tmp_path / "t.pkl"), gpus=2)

    # 前 2 名給大模型；後 2 名倒著給小模型，第 1 名和第 4 名同卡
    assert mapping == {"a": "large-0", "b": "large-1", "c": "small-1", "d": "small-0"}
    assert len(rows) == 14
    # 照到達時間排，時間不改
    assert [r["arrival_s"] for r in rows] == sorted(r["arrival_s"] for r in rows)
    assert rows[0]["arrival_s"] == 2.0
    # 每一列都要能被重播程式讀
    for row in rows:
        parse_row(row)


def test_refuses_other_classes(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.getcwd, ())

    (tmp_path / "evil.pkl").write_bytes(pickle.dumps([[], [Evil()]]))
    with pytest.raises(pickle.UnpicklingError):
        scale_trace.load_pickle(tmp_path / "evil.pkl")
