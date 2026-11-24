import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402


def test_experiment_name():
    assert data.experiment_name(Path("20261030-0017-smoke-test-24")) == "smoke-test"
    assert data.experiment_name(Path("20261030-0130-launch-check-37")) == "launch-check"
    assert data.experiment_name(Path("notes")) is None


def write_smoke(d: Path) -> None:
    (d / "mem.csv").write_text("100.0,11, 500\n100.5,22, 800\n101.0,11, [N/A]\n101.5,11, 2000\n", encoding="utf-8")
    (d / "phases.txt").write_text("100.0 idle1\n100.5 burstA\n101.5 end\n", encoding="utf-8")
    (d / "server_A.log").write_text("(EngineCore pid=11) models--Qwen--Qwen2.5-0.5B-Instruct/x\n", encoding="utf-8")
    (d / "server_B.log").write_text("(EngineCore pid=22) models--Qwen--Qwen2.5-1.5B-Instruct/y\n", encoding="utf-8")
    for name, ttft in (("burstA", 29.0), ("burstB", 844.0), ("bothA", 880.0), ("bothB", 5604.0)):
        (d / f"{name}.json").write_text(json.dumps({"mean_ttft_ms": ttft}), encoding="utf-8")


def test_load_smoke_test(tmp_path):
    write_smoke(tmp_path)
    d = data.load_smoke_test(tmp_path)

    a, b = d["series"]
    assert (a["key"], a["name"]) == ("A", "Qwen2.5-0.5B-Instruct")
    # [N/A] 要略過，時間從第一筆算起，MiB 換成 GB
    assert a["t"] == [0.0, 1.5]
    assert a["gb"] == [0.5, 2.0]
    assert b["t"] == [0.5]
    # 最後一個標記 end 只當結束時間，不算一個階段
    assert [(p["name"], p["start"], p["end"]) for p in d["phases"]] == [("idle1", 0.0, 0.5), ("burstA", 0.5, 1.5)]
    assert d["phases"][1]["label"] == "只壓 A"
    assert d["ttft"] == {("A", "alone"): 29.0, ("A", "both"): 880.0, ("B", "alone"): 844.0, ("B", "both"): 5604.0}


def test_load_smoke_test_without_memory(tmp_path):
    (tmp_path / "mem.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        data.load_smoke_test(tmp_path)


def test_load_launch_check(tmp_path):
    (tmp_path / "results.csv").write_text(
        "mode,round,startup_s,answered,total\nkvcached,1,62.4,8,8\nfixed,1,86.5,8,8\n", encoding="utf-8"
    )
    (tmp_path / "kvcached-1").mkdir()
    # 同一個 PID 出現兩次取較大值；[N/A] 略過
    (tmp_path / "kvcached-1" / "mem.csv").write_text("11, 2486\n22, 4698\n11, 2400\n33, [N/A]\n", encoding="utf-8")

    rows = data.load_launch_check(tmp_path)
    assert rows[0] == {"mode": "kvcached", "round": 1, "startup_s": 62.4, "mem_gb": pytest.approx(7.184)}
    # 沒有 mem.csv 的那輪記憶體是 None，不是 0
    assert rows[1]["mem_gb"] is None


def test_load_wake_latency(tmp_path):
    (tmp_path / "wake.csv").write_text(
        "model,method,run,total_s,ready_s,sleep_s,mem_sleep_mib,mem_mib\n"
        "7B,cold,0,43.2,43.1,,,28990\n"
        "7B,wake,1,0.66,0.64,14.7,2162,29044\n"
        "7B,cold,1,29.9,29.9,,,29762\n"
        "0.5B,cold,0,37.8,37.8,,,29794\n"
        "0.5B,wake,1,0.16,0.15,1.1,1220,29798\n"
        "0.5B,wake,2,0.17,0.15,0.07,1220,29798\n"
        "0.5B,cold,1,26.2,26.1,,,29950\n",
        encoding="utf-8",
    )
    rows = data.load_wake_latency(tmp_path)
    # 照參數量排，不是照字母或出現順序
    assert [r["model"] for r in rows] == ["0.5B", "7B"]
    # run=0 暖機不算
    assert rows[0]["wake_s"] == [0.16, 0.17]
    assert rows[0]["cold_s"] == [26.2]
    assert rows[1]["mem_sleep_gb"] == pytest.approx(2.162)


def test_load_amd_wake_latency(tmp_path):
    (tmp_path / "wake.csv").write_text(
        "model,method,run,total_s,ready_s,sleep_s,mem_sleep_mib,mem_mib\n"
        "0.5B,wake,1,0.07,0.05,0.08,1286,27414\n"
        "0.5B,cold,1,27.7,27.0,,,27940\n",
        encoding="utf-8",
    )
    rows = data.load_amd_wake_latency(tmp_path)
    assert rows[0]["model"] == "0.5B"
    assert rows[0]["wake_s"] == [0.07]
    assert rows[0]["mem_sleep_gb"] == pytest.approx(1.286)


def test_load_switch_cost(tmp_path):
    (tmp_path / "switch.csv").write_text(
        "model,method,run,total_s,ready_s,mem_idle_mib,mem_mib,host_rss_mib,n_req,n_fail,wait_mean_s,wait_max_s,note\n"
        "7B,backup,1,0.66,0.64,1154,29836,31488,4,0,0.53,0.82,\n"
        "7B,backup,2,0.65,0.64,1152,29836,31490,4,0,0.53,0.82,\n"
        "7B,cold_cached,1,29.7,29.7,2,29998,,149,0,15.3,29.9,\n"
        "0.5B,backup_l2,0,0.0,,,,,0,0,,,失敗：x\n"
        "0.5B,inplace,1,0.17,0.15,992,29954,5794,1,0,0.2,0.2,\n",
        encoding="utf-8",
    )
    rows = data.load_switch_cost(tmp_path)
    assert [r["model"] for r in rows] == ["0.5B", "7B"]
    # run=0 是探索做法失敗的紀錄，不算
    assert "backup_l2" not in rows[0]["time"]
    assert rows[1]["time"]["backup"] == [0.66, 0.65]
    assert rows[1]["rss_gb"]["backup"] == pytest.approx(31.489)
    assert "cold_cached" not in rows[1]["rss_gb"]
    assert rows[1]["idle_gb"]["cold_cached"] == pytest.approx(0.002)


def test_load_replay_results(tmp_path):
    (tmp_path / "results.csv").write_text(
        "mode,round,speedup,total,successful,overload,ttft_slo_attainment,ttft_p50_s,ttft_p95_s\n"
        "fixed,1,16,1112,1112,0,0.901,0.04,4.07\n"
        "fixed,2,16,1112,1112,0,1.0,0.04,0.08\n"
        "kvcached,1,2,1112,1112,0,1.0,0.02,\n",
        encoding="utf-8",
    )
    modes = data.load_replay_results(tmp_path)
    assert [r["attainment"] for r in modes["fixed"][16]] == [0.901, 1.0]
    # 沒有成功請求時 p95 是空的，讀成 None 不是 0
    assert modes["kvcached"][2][0]["ttft_p95_s"] is None
    (tmp_path / "combined.csv").write_text(
        "mode,round,speedup,total,successful,overload,ttft_slo_attainment,ttft_p50_s,ttft_p95_s\n"
        "fixed,3,16,1112,1112,0,0.5,0.04,4.07\n",
        encoding="utf-8",
    )
    assert data.load_replay_results(tmp_path, "combined.csv")["fixed"][16][0]["attainment"] == 0.5


def test_load_per_model_averages_rounds(tmp_path):
    for rnd, att in ((1, 0.2), (2, 0.4)):
        d = tmp_path / f"heat_t50-{rnd}" / "scale-0.125"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"per_model": {"large-1": {"ttft_slo_attainment": att}}}),
                                        encoding="utf-8")
    # 做法名稱裡的底線、數字不能被當成輪次切掉；0.125 是 8 倍速
    assert data.load_per_model(tmp_path)["heat_t50"][8]["large-1"] == pytest.approx(0.3)


def test_request_counts(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"model": "a"}\n{"model": "b"}\n{"model": "a"}\n\n', encoding="utf-8")
    assert data.request_counts(trace) == {"a": 2, "b": 1}


def test_request_arrivals(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"request_id": "r1", "arrival_s": 0.5}\n\n{"request_id": "r2", "arrival_s": 30}\n', encoding="utf-8")
    assert data.request_arrivals(trace) == {"r1": 0.5, "r2": 30.0}


def write_requests(run: Path, scale: str, rows: list[dict]) -> None:
    d = run / f"scale-{scale}"
    d.mkdir(parents=True)
    (d / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_ttft(tmp_path):
    for rnd, t in ((2, 1.5), (1, 0.5)):
        write_requests(tmp_path / f"heat_t50-{rnd}", "0.125", [
            {"request_id": "a", "status": "ok", "ttft_from_arrival_s": t},
            {"request_id": "b", "status": "http_error", "ttft_from_arrival_s": None},
        ])
    (tmp_path / "heat_t50-1" / "router").mkdir()  # 不是 scale- 開頭的子資料夾不算
    runs = data.load_ttft(tmp_path)
    # 做法名稱裡的底線、數字不能被當成輪次；輪次照數字排；沒有成功回應是 None
    assert runs == {"heat_t50": {8: [{"a": 0.5, "b": None}, {"a": 1.5, "b": None}]}}
    assert data.load_ttft(tmp_path, {"naive"}) == {}


def test_load_ttft_follows_combined_sources(tmp_path):
    old, fill = tmp_path / "20261104-1515-oversub-migrate-140", tmp_path / "20261105-0903-oversub-migrate-fill-146"
    write_requests(old / "naive-1", "1", [{"request_id": "a", "status": "ok", "ttft_from_arrival_s": 0.1}])
    write_requests(old / "naive-3", "1", [{"request_id": "a", "status": "ok", "ttft_from_arrival_s": 9.0}])
    write_requests(fill / "naive-3", "1", [{"request_id": "a", "status": "ok", "ttft_from_arrival_s": 0.3}])
    (fill / "combined.csv").write_text(
        "mode,round,speedup,source\n"
        "naive,1,1,20261104-1515-oversub-migrate-140\n"
        "naive,3,1,20261105-0903-oversub-migrate-fill-146\n",
        encoding="utf-8",
    )
    # 第 3 輪要用補跑的那份，不是原本中斷的那份
    assert data.load_ttft(fill) == {"naive": {1: [{"a": 0.1}, {"a": 0.3}]}}


def test_attainment_counts_failures_in_denominator():
    assert data.attainment({"a": 0.5, "b": 2.0, "c": 2.5, "d": None}, 2.0) == 0.5


def test_percentile_interpolates_like_replay_client():
    assert data.percentile([0.0, 1.0, 2.0, 3.0], 0.5) == pytest.approx(1.5)
    # 21 個值的第 95 百分位剛好落在第 20 個（從 0 算第 19 個）與最後一個的中間
    assert data.percentile([float(i) for i in range(21)], 0.95) == pytest.approx(19.0)
    assert data.percentile([5.0], 0.95) == 5.0


def test_ttft_summary_averages_rounds():
    runs = [
        {"a": 0.5, "b": 3.0, "c": 20.0, "d": None},  # 第 1 輪：d 沒有回應
        {"a": 1.0, "b": 1.5, "c": 8.0, "d": 40.0},
    ]
    s = data.ttft_summary(runs, (2.0, 10.0, 60.0))
    # 2 秒：第 1 輪 1/4、第 2 輪 2/4；10 秒：2/4、3/4；60 秒：3/4、4/4。失敗的 d 一律算在分母
    assert s["attainment"] == pytest.approx({2.0: 0.375, 10.0: 0.625, 60.0: 0.875})
    assert s["responded"] == pytest.approx((3 / 4 + 1) / 2)
    # 中位數只看有回應的：第 1 輪 [0.5, 3, 20] 是 3，第 2 輪 [1, 1.5, 8, 40] 是 4.75
    assert s["median_s"] == pytest.approx((3.0 + 4.75) / 2)
    assert s["p95_s"] == pytest.approx((data.percentile([0.5, 3.0, 20.0], 0.95)
                                        + data.percentile([1.0, 1.5, 8.0, 40.0], 0.95)) / 2)
    assert s["rounds"] == 2 and s["requests"] == 4


def test_ttft_summary_threshold_never_lowers_attainment():
    runs = [{"a": 0.1, "b": 2.5, "c": 11.0, "d": None}]
    curve = data.ttft_summary(runs, (0.5, 1, 2, 5, 10, 30))["attainment"]
    values = [curve[s] for s in sorted(curve)]
    assert values == sorted(values)
    # 門檻再寬也追不上沒回應的請求：上限是有回應的比例
    assert values[-1] == data.ttft_summary(runs, (30,))["responded"]


def test_gap_vs_fixed():
    modes = {
        "fixed": {1: [{"attainment": 0.60}, {"attainment": 0.62}]},
        "naive": {1: [{"attainment": 0.70}, {"attainment": 0.80}]},
    }
    gap = data.gap_vs_fixed(modes)
    # 固定切分平均 0.61，兩輪差距是 9 與 19 個百分點
    assert gap["naive"][1]["mean"] == pytest.approx(14)
    assert gap["naive"][1]["low"] == pytest.approx(9)
    assert gap["naive"][1]["high"] == pytest.approx(19)
    assert "fixed" not in gap
