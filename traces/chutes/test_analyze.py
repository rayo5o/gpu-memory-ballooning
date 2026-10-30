import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402


def test_merge_busy_joins_overlapping_requests():
    s = np.array([0.0, 1.0, 5.0, 6.0])
    e = np.array([2.0, 3.0, 5.5, 9.0])
    assert analyze.merge_busy(s, e).tolist() == [[0.0, 3.0], [5.0, 5.5], [6.0, 9.0]]


def test_merge_busy_keeps_long_request_covering_later_ones():
    # 第一個請求很長，後面兩個都在它裡面，應該只有一段
    s = np.array([0.0, 1.0, 2.0])
    e = np.array([10.0, 2.0, 3.0])
    assert analyze.merge_busy(s, e).tolist() == [[0.0, 10.0]]


def test_merge_gaps_only_merges_short_idle():
    iv = np.array([[0.0, 3.0], [5.0, 5.5], [6.0, 9.0]])
    assert analyze.merge_gaps(iv, 0).tolist() == iv.tolist()
    assert analyze.merge_gaps(iv, 1).tolist() == [[0.0, 3.0], [5.0, 9.0]]
    assert analyze.merge_gaps(iv, 5).tolist() == [[0.0, 9.0]]


def test_time_weighted_active_is_exact():
    intervals = {"x": np.array([[0.0, 3.0], [5.0, 5.5], [6.0, 9.0]]), "y": np.array([[0.0, 10.0]])}
    avg, _ = analyze.time_weighted_active(intervals, ["x", "y"], span=10, bucket=5)
    # 前 5 秒：y 5 秒 + x 3 秒 = 8；後 5 秒：y 5 秒 + x 0.5 + 3 秒 = 8.5
    assert np.allclose(avg, [1.6, 1.7])
