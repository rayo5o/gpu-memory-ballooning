import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result_checks import Check  # noqa: E402


def finish_code(c):
    with pytest.raises(SystemExit) as e:
        c.finish()
    return e.value.code


def test_all_good_passes(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"completed": 10, "failed": 0}), encoding="utf-8")
    (tmp_path / "results.csv").write_text("x\n1\n2\n", encoding="utf-8")
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "launch.log").write_text("就緒\n收到 SIGTERM，已關閉全部模型\n", encoding="utf-8")
    c = Check(str(tmp_path))
    c.bench_ok("a.json", expected=10)
    assert len(c.csv_rows("results.csv", expected=2)) == 2
    c.launch_logs_ok()
    assert finish_code(c) == 0


def test_failed_requests_fail(tmp_path):
    # vllm bench serve 有請求失敗時照樣以 0 結束，要靠這裡抓
    (tmp_path / "a.json").write_text(json.dumps({"completed": 7, "failed": 3}), encoding="utf-8")
    c = Check(str(tmp_path))
    c.bench_ok("a.json", expected=10)
    assert finish_code(c) == 1


def test_missing_files_and_wrong_count_fail(tmp_path):
    (tmp_path / "results.csv").write_text("x\n1\n", encoding="utf-8")
    c = Check(str(tmp_path))
    c.bench_ok("missing.json", expected=10)
    c.csv_rows("results.csv", expected=2)
    assert len(c.problems) == 2
    assert finish_code(c) == 1


def test_crashed_model_fails(tmp_path):
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "launch.log").write_text("錯誤：small 執行中掛掉（結束碼 0）\n", encoding="utf-8")
    c = Check(str(tmp_path))
    c.launch_logs_ok()
    assert "r1/launch.log" in c.problems[0]
