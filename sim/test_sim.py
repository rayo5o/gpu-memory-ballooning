import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.__main__ import MODEL_TABLE  # noqa: E402
from sim.engine import (  # noqa: E402
    REQUEST_OVERHEAD_S, STEP_OVERHEAD_S, WAKE_S, GiB, ModelCfg, SimConfig, Simulation, TraceReq, simulate, summarize,
)
from sim.workload import (  # noqa: E402
    LARGE, SMALL, calibration_models, fixed_kv_tokens, load_trace, scaled_models, scaled_trace,
)


def one_model(kv_tokens: int = 100_000, resident: bool = True) -> list[ModelCfg]:
    return [ModelCfg("m", LARGE, 0, resident, kv_tokens)]


def test_single_request_ttft_is_one_prefill_step():
    stats = simulate(SimConfig("kvcached"), one_model(), [TraceReq("1", "m", 0.0, 2000, 3)])
    out = stats.outcomes[0]
    # 1.5B 的 prefill 速度見 router/__main__.py 的 MODEL_TABLE
    assert out.ttft_s == pytest.approx(STEP_OVERHEAD_S[LARGE] + 2000 / MODEL_TABLE[LARGE][2] + REQUEST_OVERHEAD_S)
    assert out.finish_s > out.ttft_s - REQUEST_OVERHEAD_S


def test_fixed_queues_when_kv_is_full():
    # KV 只放得下一個做完的請求：兩個都先放進去，長大後空間不夠，後加入的被搶占，等前一個做完才重算
    trace = [TraceReq("a", "m", 0.0, 100, 200), TraceReq("b", "m", 0.0, 100, 200)]
    small = simulate(SimConfig("fixed"), one_model(kv_tokens=320), trace)
    big = simulate(SimConfig("fixed"), one_model(kv_tokens=100_000), trace)
    a, b = small.outcomes
    assert b.preempted >= 1
    assert b.finish_s > a.finish_s + 0.5
    assert big.preemptions == 0
    assert big.outcomes[1].finish_s < a.finish_s + 0.1


def test_fixed_drops_request_that_never_fits():
    stats = simulate(SimConfig("fixed"), one_model(kv_tokens=64), [TraceReq("a", "m", 0.0, 100, 10)])
    assert stats.outcomes[0].ttft_s is None
    assert summarize(stats, 2.0)["ttft_slo_attainment"] == 0


def test_kvcached_shares_memory_between_models_on_one_gpu():
    # 每個模型在 fixed 只有 320 個 token，kvcached 共用整張卡，兩個請求可以同時跑完
    models = [ModelCfg("a", SMALL, 0, True, 320), ModelCfg("b", SMALL, 0, True, 320)]
    trace = [TraceReq("1", "a", 0.0, 100, 200), TraceReq("2", "a", 0.0, 100, 200)]
    fixed = simulate(SimConfig("fixed"), models, trace)
    shared = simulate(SimConfig("kvcached"), models, trace)
    assert fixed.preemptions >= 1
    assert shared.preemptions == 0
    assert shared.outcomes[1].finish_s < fixed.outcomes[1].finish_s


def test_non_resident_model_is_unserved_without_router_but_woken_with_router():
    trace = [TraceReq("1", "m", 0.0, 100, 5)]
    assert simulate(SimConfig("kvcached"), one_model(resident=False), trace).outcomes[0].ttft_s is None
    for mode in ("paper", "author"):
        stats = simulate(SimConfig(mode), one_model(resident=False), trace)
        assert stats.wakes == 1
        assert stats.outcomes[0].ttft_s >= WAKE_S[LARGE]


def test_author_sleeps_idle_model_and_wakes_it_again():
    trace = [TraceReq("1", "m", 0.0, 100, 5), TraceReq("2", "m", 120.0, 100, 5)]
    stats = simulate(SimConfig("author"), one_model(), trace)
    assert stats.sleeps == 1 and stats.wakes == 1
    assert stats.outcomes[1].ttft_s >= WAKE_S[LARGE]


def test_wake_waits_until_weights_fit():
    # 兩個 7B 加開銷約 30 GiB，第三個放不下：要等閒置的 c 被休眠才醒得來
    big = "Qwen/Qwen2.5-7B-Instruct"
    models = [ModelCfg("a", big, 0, True), ModelCfg("c", big, 0, True), ModelCfg("b", big, 0, False)]
    trace = [TraceReq("1", "a", 0.0, 100, 5), TraceReq("2", "b", 1.0, 100, 5)]
    stats = simulate(SimConfig("author"), models, trace)
    a, b = stats.outcomes
    # author 要等 c 閒置超過 50 秒（從時間 0 算）才讓它休眠，b 在第 1 秒到達，所以等了約 49 秒
    assert b.ttft_s > 49 - 0.1


def test_fixed_kv_tokens_close_to_vllm_logs():
    # #16 的 vLLM 啟動紀錄：16% 時 1.5B 有 44,016 個 token、0.5B 有 288,512 個
    assert fixed_kv_tokens(LARGE, 0.16, GiB) == pytest.approx(44_016, rel=0.1)
    assert fixed_kv_tokens(SMALL, 0.16, GiB) == pytest.approx(288_512, rel=0.1)


def test_calibration_matches_main_experiment_direction():
    # #16 第 1 輪：大模型 KV 只有 18,128 個 token 時 fixed 在 16 倍速掉分；第 2、3 輪 44,016 個則全部達標
    trace = load_trace(time_scale=0.0625)
    low = summarize(simulate(SimConfig("fixed"), calibration_models(18_128), trace), 2.0)
    high = summarize(simulate(SimConfig("fixed"), calibration_models(44_016), trace), 2.0)
    shared = summarize(simulate(SimConfig("kvcached"), calibration_models(), trace), 2.0)
    assert low["ttft_slo_attainment"] < 0.95
    assert high["ttft_slo_attainment"] == 1.0
    assert shared["ttft_slo_attainment"] == 1.0


def test_scaled_workload_shapes():
    trace, origin = scaled_trace(copies=2, seed=0, time_scale=1.0)
    assert len(trace) == 2 * len(load_trace())
    assert len(origin) == 16
    models = scaled_models(trace, n_gpus=4)
    assert len(models) == 16
    assert {m.gpu for m in models} == {0, 1, 2, 3}
    # 固定切分的模型分到的 KV 都是正的
    assert all(m.fixed_kv_tokens > 0 for m in models if m.resident)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        simulate(SimConfig("nope"), one_model(), [])


def test_migrate_moves_idle_model_and_serves_it_on_new_gpu():
    models = [ModelCfg("a", LARGE, 0, True), ModelCfg("b", SMALL, 1, True)]
    sim = Simulation(SimConfig("paper-migrate"), models, [TraceReq("1", "a", 1.0, 100, 5)])
    a = sim.models["a"]
    sim._migrate(a, 1)
    assert a.cfg.gpu == 1 and not a.awake
    assert sim.policy.specs["a"].gpu == 1
    assert a in sim.gpus[1].models and a not in sim.gpus[0].models
    stats = sim.run()
    assert stats.migrations == 1 and stats.wakes == 1
    assert stats.outcomes[0].ttft_s >= WAKE_S[LARGE]


def test_migrate_skips_awake_model_with_requests():
    models = [ModelCfg("a", LARGE, 0, True), ModelCfg("b", SMALL, 1, True)]
    sim = Simulation(SimConfig("paper-migrate"), models, [])
    sim.models["a"].running.append(object())
    sim._migrate(sim.models["a"], 1)
    assert sim.models["a"].cfg.gpu == 0 and sim.stats.migrations == 0


def test_migration_threshold_blocks_small_gains():
    # a 在第 0 張卡一直有請求，b 閒著：門檻 0 時 Algorithm 1 會把 b 搬到空一點的第 1 張卡；
    # 門檻 1.0 遠大於這裡的 KVPR 差距，不搬
    models = [ModelCfg("a", SMALL, 0, True), ModelCfg("b", SMALL, 0, True), ModelCfg("c", SMALL, 1, True)]
    trace = [TraceReq(str(i), "a", 0.5 * i, 100, 5) for i in range(80)]
    eager = simulate(SimConfig("paper-migrate"), models, trace)
    strict = simulate(SimConfig("paper-migrate", migration_threshold=1.0), models, trace)
    assert eager.migrations >= 1
    assert strict.migrations == 0
    # 門檻只影響搬不搬，請求照樣全部做完
    assert all(o.finish_s is not None for o in strict.outcomes)


def test_paper_migrate_makes_room_instead_of_waiting():
    # 跟 test_wake_waits_until_weights_fit 同樣三個 7B：author 要等 c 閒置 50 秒，paper-migrate 立刻讓 c 休眠
    big = "Qwen/Qwen2.5-7B-Instruct"
    models = [ModelCfg("a", big, 0, True), ModelCfg("c", big, 0, True), ModelCfg("b", big, 0, False)]
    trace = [TraceReq("1", "a", 0.0, 100, 5), TraceReq("2", "b", 1.0, 100, 5)]
    stats = simulate(SimConfig("paper-migrate"), models, trace)
    assert stats.outcomes[1].ttft_s < 1
