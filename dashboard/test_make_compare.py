import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_compare  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def write_run(d: Path, ttft_x: float) -> Path:
    """一張卡的兩個模型 x、y 放在 Slurm 分到的第 3 張卡，z 在第 2 張；4 倍速那段從 1000 秒開始。"""
    d.mkdir()
    (d / "models.yaml").write_text(
        "models:\n"
        "  - {name: x, model: Qwen/Qwen2.5-7B-Instruct, gpu: 3, extra_args: []}\n"
        "  - {name: y, model: Qwen/Qwen2.5-3B-Instruct, gpu: 3, extra_args: []}\n"
        "  - {name: z, model: Qwen/Qwen2.5-3B-Instruct, gpu: 2, extra_args: []}\n", encoding="utf-8")
    (d / "phases.txt").write_text("900.0 scale0.5\n1000.0 scale0.25\n1100.0 scale0.125\n", encoding="utf-8")
    # 整張卡的 gpu 行、這段以外的紀錄都不該出現
    (d / "mem.csv").write_text(
        "999.5,gpu,0, 6000\n990.0,11, 1700\n999.5,11, 1700\n1000.5,11, 16000\n1000.5,22, 1700\n1000.5,33, 9000\n"
        "1050.0,11, 1700\n1080.0,11, 1700\n", encoding="utf-8")
    for key, pid in (("x", 11), ("y", 22), ("z", 33)):
        (d / f"server_{key}.log").write_text(f"(EngineCore pid={pid}) start\n", encoding="utf-8")
    seg = d / "scale-0.25"
    seg.mkdir()
    (seg / "summary.json").write_text('{"duration_s": 50.0}', encoding="utf-8")
    rows = [{"model": "x", "scheduled_s": 1.0, "ttft_from_arrival_s": ttft_x},
            {"model": "y", "scheduled_s": 2.0, "ttft_from_arrival_s": None},
            {"model": "z", "scheduled_s": 3.0, "ttft_from_arrival_s": 0.1}]
    (seg / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return d


def test_build_crops_one_speed_and_one_gpu(tmp_path):
    a = write_run(tmp_path / "a", 0.5)
    b = write_run(tmp_path / "b", 30.0)
    data = make_compare.build([("左", a), ("右", b)], speed=4, gpu=1, captions=[])
    left = data["sides"][0]
    # 卡號 2、3 照順序變成 0、1；z 在另一張卡，不畫
    assert [m["key"] for m in left["models"]] == ["x", "y"]
    assert left["models"][0]["name"] == "Qwen2.5-7B-Instruct"
    # 時間從這段開始算，前後只多留 1 秒；1050 秒之後超出這段（50 秒），不要
    assert left["models"][0]["series"] == [[-0.5, 1700], [0.5, 16000], [50.0, 1700]]
    assert left["models"][0]["requests"] == [[1.0, 0.5]]
    assert left["models"][1]["requests"] == [[2.0, None]]
    assert data["sides"][1]["models"][0]["requests"] == [[1.0, 30.0]]
    assert data["duration"] == 50.0 and data["sloS"] == 2.0


def test_missing_speed_is_reported(tmp_path):
    a = write_run(tmp_path / "a", 0.5)
    with pytest.raises(SystemExit):
        make_compare.build([("左", a), ("右", a)], speed=1, gpu=1, captions=[])


def test_captions_sorted_by_time(tmp_path):
    cap = tmp_path / "cap.json"
    cap.write_text('{"30": "後", "0": "前"}', encoding="utf-8")
    assert make_compare.read_captions(cap) == [[0.0, "前"], [30.0, "後"]]
    assert make_compare.read_captions(None) == []


def test_template_has_placeholder_and_repo_captions_parse():
    assert make_compare.PLACEHOLDER in make_compare.TEMPLATE.read_text(encoding="utf-8")
    captions = make_compare.read_captions(ROOT / "dashboard" / "captions" / "oversub-4x.json")
    assert captions[0][0] == 0 and len(captions) >= 5


def test_real_oversub_demo_matches_results():
    # 第 1 張卡的總達標比例要跟原始逐筆紀錄一致：單純隨用隨借 277/583、照熱度讓位 420/583
    runs = [("單純隨用隨借", ROOT / "results/20261102-1247-main-oversub-110/naive-1"),
            ("照熱度讓位", ROOT / "results/20261105-1132-main-heat-152/heat_t50-1")]
    data = make_compare.build(runs, speed=4, gpu=1, captions=[])
    for side, want in zip(data["sides"], (277, 420)):
        reqs = [r for m in side["models"] for r in m["requests"]]
        assert len(reqs) == 583
        assert sum(1 for _, ttft in reqs if ttft is not None and ttft <= 2) == want
