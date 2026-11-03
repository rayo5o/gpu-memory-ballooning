import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_job import from_issue, repeat_count  # noqa: E402


def body(repeats):
    return f"### 實驗腳本\n\nexperiments/x/run.sbatch\n\n### 對照組\n\n固定切分\n\n### 每種設定跑幾次\n\n{repeats}\n"


def test_plain_number():
    assert repeat_count("3") == 3


def test_number_with_unit():
    assert repeat_count("5 次") == 5


def test_model_size_before_count_is_ignored():
    # #124 的寫法：舊版只取第一個數字，抓到 0.5B 的 0 而拒絕送出
    assert repeat_count("每種做法 × 每種模型大小（0.5B、1.5B、3B、7B）各 5 次") == 5


def test_leading_decimal_is_not_a_count():
    assert repeat_count("0.5B 模型") is None


def test_no_number():
    assert repeat_count("很多次") is None


def test_enough_repeats_returns_script():
    assert from_issue(body("5 次")) == "experiments/x/run.sbatch"


def test_too_few_repeats_shows_what_was_read():
    with pytest.raises(SystemExit) as e:
        from_issue(body("2 次"))
    assert "「2 次」" in str(e.value) and "認成 2 次" in str(e.value)
