import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.__main__ import MODEL_TABLE  # noqa: E402
from sim.engine import (  # noqa: E402
    REQUEST_OVERHEAD_S, SLEEP_S, STEP_OVERHEAD_S, WAKE_S, GiB, ModelCfg, SimConfig, Simulation, TraceReq, simulate,
    summarize,
)
from sim.workload import (  # noqa: E402
    BIG, LARGE, MID, SMALL, calibration_models, fixed_kv_tokens, load_trace, oversub_models, scaled_models, scaled_trace,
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


# ---- 超賣（#169）----

def two_big(reject_after_s=None, mode="naive", **extra) -> tuple[list[ModelCfg], SimConfig]:
    """一張卡兩個 7B，每卡預算 22 GiB 只放得下一個醒著，跟超賣實驗一樣一開始都睡著。"""
    models = [ModelCfg("a", BIG, 0, resident=False), ModelCfg("b", BIG, 0, resident=False)]
    return models, SimConfig(mode, usable_bytes=22 * GiB, reject_after_s=reject_after_s, **extra)


def test_budget_lets_idle_model_yield_and_power_ops_take_turns():
    models, cfg = two_big()
    stats = simulate(cfg, models, [TraceReq("1", "a", 0.0, 100, 3), TraceReq("2", "b", 0.1, 100, 3)])
    a, b = stats.outcomes
    assert a.ttft_s == pytest.approx(WAKE_S[BIG], abs=0.1)
    # b 要等 a 做完、閒下來才讓位：a 休眠做完才開始喚醒 b，同一張卡的休眠、喚醒不重疊
    assert b.ttft_s > a.finish_s - b.arrival_s + SLEEP_S[BIG] + WAKE_S[BIG] - 0.05
    assert (stats.wakes, stats.sleeps, stats.overcommits) == (2, 1, 0)


def test_budget_never_wakes_both_big_models_together():
    models, cfg = two_big()
    sim = Simulation(cfg, models, [TraceReq(str(i), "ab"[i % 2], i * 0.05, 100, 50) for i in range(40)])
    awake_both = []
    orig = sim._run_power

    def check(gpu):
        orig(gpu)
        awake_both.append(all(m.awake for m in sim.models.values()))
    sim._run_power = check
    sim.run()
    assert not any(awake_both)


def test_reject_after_s_gives_up_on_request_stuck_behind_busy_model():
    # a 的長請求佔著卡約 20 秒，b 等不到喚醒；1 秒後拒絕，算未達標
    models, cfg = two_big(reject_after_s=1)
    stats = simulate(cfg, models, [TraceReq("1", "a", 0.0, 100, 2000), TraceReq("2", "b", 0.1, 100, 3)])
    a, b = stats.outcomes
    assert a.ttft_s is not None and b.ttft_s is None
    assert stats.rejected == 1 and summarize(stats, 2.0)["rejected"] == 1


def test_heat_needs_budget_and_budget_rejects_unsupported_modes():
    with pytest.raises(ValueError):
        Simulation(SimConfig("heat"), one_model(), [])
    with pytest.raises(ValueError):
        Simulation(SimConfig("kvcached", usable_bytes=22 * GiB), one_model(), [])


def test_heat_runs_with_budget():
    models, cfg = two_big(mode="heat", heat_threshold=0.5)
    trace = [TraceReq(str(i), "a" if i < 5 else "b", i * 0.2, 100, 20) for i in range(30)]
    stats = simulate(cfg, models, trace)
    assert all(o.ttft_s is not None for o in stats.outcomes)


def test_budget_migrate_keeps_weights_on_old_gpu_until_sleep_finishes():
    models = [ModelCfg("a", BIG, 0, resident=False, backup_gpu=1), ModelCfg("b", MID, 1, resident=False)]
    sim = Simulation(SimConfig("paper", usable_bytes=22 * GiB), models, [])
    a = sim.models["a"]
    a.awake = True
    sim._power(a, "sleep")
    sim._migrate_budget(a, 0, 1)
    footprint = a.weight_bytes + sim.cfg.model_overhead_bytes
    assert a.cfg.gpu == 1 and a in sim.gpus[1].models and not a.awake
    assert sim.gpus[0].ghost_bytes == footprint  # 原卡那份還在睡，記憶體還沒還
    sim.run()
    assert sim.gpus[0].ghost_bytes == 0 and sim.stats.migrations == 1


def test_oversub_models_follow_experiment_files():
    assert sum(m.resident for m in oversub_models("5090x2", fixed=True)) == 4
    assert sum(m.resident for m in oversub_models("5090x4", fixed=True)) == 8
    assert not any(m.resident for m in oversub_models("5090x4"))
    backups = {m.name: m.backup_gpu for m in oversub_models("5090x4", backups=True) if m.backup_gpu is not None}
    assert backups == {"large-3": 1, "large-4": 2, "large-5": 3, "small-1": 0}


def test_oversub_fixed_matches_real_exactly():
    # 固定切分放上卡的模型請求都很快，沒放上卡的全部失敗：模擬應該跟 #110 的 62.1% 完全一樣
    from sim.runs import OVERSUB_CASES, oversub_one
    case = next(i for i, c in enumerate(OVERSUB_CASES) if c[0] == "5090x2" and c[2] == "fixed")
    row = oversub_one((case, 1, 1.0))
    assert row["sim_attainment"] == pytest.approx(row["real_attainment"], abs=0.001)
