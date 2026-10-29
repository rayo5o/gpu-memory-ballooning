import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_replay  # noqa: E402


def write_run(d: Path) -> None:
    (d / "mem.csv").write_text(
        "100.0,11, 500\n100.5,22, 800\n101.0,11, 2048\n101.0,22, [N/A]\n101.5,22, 4096\n", encoding="utf-8"
    )
    (d / "phases.txt").write_text("100.2 idle1\n100.8 burstA\n101.6 end\n", encoding="utf-8")
    (d / "server_A.log").write_text(
        "(EngineCore pid=11) model='/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/x'\n", encoding="utf-8"
    )
    (d / "server_B.log").write_text(
        "(EngineCore pid=22) model='/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/y'\n", encoding="utf-8"
    )


def test_build_maps_pid_to_model_and_phase(tmp_path):
    write_run(tmp_path)
    data = make_replay.build(tmp_path, gpus=1, capacity_mib=32607)

    assert [m["key"] for m in data["models"]] == ["A", "B"]
    assert data["models"][0]["name"] == "Qwen2.5-0.5B-Instruct"
    assert data["models"][0]["series"] == [[0.0, 500.0], [1.0, 2048.0]]
    # [N/A] 那行要略過
    assert data["models"][1]["series"] == [[0.5, 800.0], [1.5, 4096.0]]
    assert [p["label"] for p in data["phases"]] == ["閒置", "只壓 A", "結束"]
    assert data["duration"] == 1.6


def test_unknown_pid_falls_back_to_pid_label(tmp_path):
    (tmp_path / "mem.csv").write_text("0,7, 100\n1,7, 200\n", encoding="utf-8")
    data = make_replay.build(tmp_path, gpus=1, capacity_mib=1000)
    assert data["models"][0]["name"] == "PID 7"
    assert data["phases"] == []


def test_gpu_column_expands_gpu_count(tmp_path):
    (tmp_path / "mem.csv").write_text("0,7, 100, 0\n0,8, 100, 3\n", encoding="utf-8")
    data = make_replay.build(tmp_path, gpus=1, capacity_mib=1000)
    assert data["gpus"] == 4
    assert sorted(m["gpu"] for m in data["models"]) == [0, 3]


def test_output_html_embeds_data(tmp_path):
    write_run(tmp_path)
    data = make_replay.build(tmp_path, gpus=1, capacity_mib=32607)
    html = make_replay.TEMPLATE.read_text(encoding="utf-8")
    assert make_replay.PLACEHOLDER in html
    out = html.replace(make_replay.PLACEHOLDER, json.dumps(data, ensure_ascii=False))
    assert "Qwen2.5-1.5B-Instruct" in out


def test_captions_are_embedded(tmp_path):
    write_run(tmp_path)
    cap = tmp_path / "cap.json"
    cap.write_text('{"start": "啟動中", "burstA": "壓 A"}', encoding="utf-8")
    data = make_replay.build(tmp_path, gpus=1, capacity_mib=32607, captions=make_replay.read_captions(cap))
    assert data["captions"] == {"start": "啟動中", "burstA": "壓 A"}
    assert make_replay.read_captions(tmp_path / "missing.json") == {}
