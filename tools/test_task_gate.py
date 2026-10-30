import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_gate import blockers  # noqa: E402


def run(n, task, labels, state="CLOSED", rerun="", reason=None):
    body = f"### 實驗腳本\n\nexperiments/x/run.sbatch\n\n### 對應的任務 issue\n\n#{task}\n"
    if rerun:
        body += f"\n### 補跑哪一張\n\n{rerun}\n"
    return {"number": n, "title": f"[跑實驗] x{n}", "body": body, "state": state, "stateReason": reason,
            "labels": [{"name": lb} for lb in labels]}


def test_no_runs_passes():
    assert blockers(7, []) == []


def test_done_and_merged_passes():
    assert blockers(7, [run(47, 7, ["experiment", "gpu-done"])]) == []


def test_still_running_blocks():
    assert "還沒跑完" in blockers(7, [run(59, 7, ["experiment", "needs-gpu-run"], state="OPEN")])[0]


def test_done_but_not_merged_blocks():
    assert "還沒合併" in blockers(7, [run(47, 7, ["experiment", "gpu-done"], state="OPEN")])[0]


def test_failed_blocks():
    assert "沒通過檢查" in blockers(7, [run(47, 7, ["experiment", "gpu-failed"])])[0]


def test_failed_then_rerun_passes():
    issues = [run(47, 7, ["experiment", "gpu-failed"]), run(59, 7, ["experiment", "gpu-done"], rerun="#47")]
    assert blockers(7, issues) == []


def test_rerun_must_itself_succeed():
    issues = [run(47, 7, ["experiment", "gpu-failed"]), run(59, 7, ["experiment", "gpu-failed"], rerun="#47")]
    assert len(blockers(7, issues)) == 2


def test_other_task_and_not_planned_ignored():
    issues = [run(47, 8, ["experiment", "gpu-failed"]),
              run(48, 7, ["experiment", "gpu-failed"], reason="NOT_PLANNED")]
    assert blockers(7, issues) == []


def test_task_number_is_not_prefix_matched():
    assert blockers(7, [run(47, 70, ["experiment", "gpu-failed"])]) == []
