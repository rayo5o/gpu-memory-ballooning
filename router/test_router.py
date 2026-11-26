import asyncio
import json
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.policies import (AuthorPolicy, HeatPolicy, MemoryBudget, ModelSpec, NaivePolicy,  # noqa: E402
                             PaperPolicy, Pending, make_policy)
from router.server import Router  # noqa: E402

GiB = 1024 ** 3
SPECS = [ModelSpec("large-0", 0, 3 * GiB, 28672, 2048), ModelSpec("small-0", 0, GiB, 12288, 2048)]


def paper(**kw) -> PaperPolicy:
    return PaperPolicy(SPECS, 2, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1, **kw)


def test_paper_skips_long_request_that_would_make_others_late():
    # 跟 docs/論文與程式差異.md L01 的反例一樣：長請求 2 秒，兩個短請求各 0.5 秒
    p = PaperPolicy(SPECS, 2.1, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1)
    p.arrive(Pending("long", "large-0", 0, 4096, 10))
    p.arrive(Pending("a", "large-0", 0, 1024, 10))
    p.arrive(Pending("b", "small-0", 0, 1024, 10))
    d = p.decide(0)
    assert d.dispatch == ["a", "b"]
    # 長請求沒被丟掉，超過期限後照樣送出並記為逾期
    d = p.decide(2.2)
    assert d.dispatch == ["long"]
    assert d.notes[0]["event"] == "late"


def test_paper_does_not_sleep_when_everything_fits():
    p = paper(placement_period_s=10)
    p.decide(0)
    d = p.decide(10)
    assert d.sleep == []
    assert d.notes[-1]["event"] == "placement"


def test_author_orders_by_latest_start_time():
    a = AuthorPolicy(SPECS, 2)
    # 先到但很短的請求：priority = 0 + 2 - 0.2；後到但很長的請求：0.5 + 2 - 2.0，比較小，先送
    a.arrive(Pending("short", "small-0", 0, 10, 10))
    a.arrive(Pending("long", "large-0", 0.5, 8192, 10))
    assert a.decide(0.5).dispatch == ["long", "short"]


def test_author_backend_limit_uses_snapshot():
    a = AuthorPolicy(SPECS, 2)
    for i in range(11):
        a.arrive(Pending(f"x{i}", "small-0", 0, 10, 10))
    # 開始時還沒回第一個字的是 0 個，本輪 11 個全部放行（作者程式 L04 的行為）
    assert len(a.decide(0).dispatch) == 11
    a.arrive(Pending("y", "small-0", 1, 10, 10))
    # 現在已有 11 個大於門檻 10，先不送
    assert a.decide(1).dispatch == []
    a.first_token("small-0")
    assert a.decide(1.1).dispatch == ["y"]


def test_author_idle_eviction_and_wake_on_arrival():
    a = AuthorPolicy(SPECS, 2)
    a.arrive(Pending("x", "small-0", 0, 10, 10))
    a.decide(0)
    a.finished("small-0", got_first_token=False)
    # 剛啟動不算閒置
    assert a.decide(0).sleep == []
    # large-0 從沒收到請求、從啟動算起閒置超過 50 秒；small-0 上次請求在 0 秒
    assert a.decide(50.5).sleep == ["large-0", "small-0"]
    assert a.arrive(Pending("z", "small-0", 60, 10, 10)) == ["small-0"]


def test_router_streams_and_wakes_through_fake_backend(tmp_path):
    calls = []

    async def chat(request):
        payload = await request.json()
        calls.append(("chat", payload["model"]))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def power(request):
        calls.append((request.path, None))
        return web.json_response({})

    async def run():
        backend = web.Application()
        backend.router.add_post("/v1/chat/completions", chat)
        backend.router.add_post("/sleep", power)
        backend.router.add_post("/wake_up", power)
        b_runner = web.AppRunner(backend)
        await b_runner.setup()
        await web.TCPSite(b_runner, "127.0.0.1", 18311).start()

        policy = AuthorPolicy(SPECS, 2)
        policy.awake["small-0"] = False  # 假裝已經休眠，請求一到就要先喚醒
        router = Router(policy, {s.name: "http://127.0.0.1:18311" for s in SPECS}, tmp_path / "events.jsonl")
        r_runner = web.AppRunner(router.app())
        await r_runner.setup()
        await web.TCPSite(r_runner, "127.0.0.1", 18312).start()
        try:
            async with aiohttp.ClientSession() as s:
                body = {"model": "small-0", "messages": [{"role": "user", "content": "Hello Hello"}],
                        "max_tokens": 5, "stream": True}
                async with s.post("http://127.0.0.1:18312/v1/chat/completions", json=body) as r:
                    text = await r.text()
                async with s.post("http://127.0.0.1:18312/v1/chat/completions",
                                  json=dict(body, model="nope")) as r:
                    missing = r.status
        finally:
            await r_runner.cleanup()
            await b_runner.cleanup()
        return text, missing

    text, missing = asyncio.run(run())
    assert "[DONE]" in text and '"hi"' in text
    assert missing == 404
    # 先喚醒才轉送
    assert calls == [("/wake_up", None), ("chat", "small-0")]
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    wake = next(e for e in events if e["event"] == "wake")
    assert wake["model"] == "small-0" and wake["ok"]
    assert any(e["event"] == "dispatch" for e in events)


# 超賣（#100）：一張卡 3 個模型，每個權重 10 GiB、開銷 1 GiB，卡上只放得下 2 個
OVER = [ModelSpec("a", 0, 10 * GiB, 28672, 2048), ModelSpec("b", 0, 10 * GiB, 28672, 2048),
        ModelSpec("c", 0, 10 * GiB, 28672, 2048)]
BUDGET = MemoryBudget(usable_bytes=22 * GiB, overhead_bytes=1 * GiB)


def asleep(policy):
    for name in policy.awake:
        policy.awake[name] = False
    return policy


def test_naive_sends_everything_in_arrival_order():
    n = NaivePolicy(SPECS, 2)
    n.arrive(Pending("x", "large-0", 0, 10, 10))
    n.arrive(Pending("y", "small-0", 0.1, 10, 10))
    d = n.decide(100)
    assert d.dispatch == ["x", "y"] and d.sleep == [] and d.wake == []


def test_budget_wakes_only_in_decide_and_evicts_least_recent_idle():
    n = asleep(NaivePolicy(OVER, 2, BUDGET))
    assert n.arrive(Pending("r1", "a", 1, 10, 10)) == []  # 有預算時不在 arrive 喚醒
    n.arrive(Pending("r2", "b", 2, 10, 10))
    d = n.decide(2)
    assert d.wake == ["a", "b"] and d.sleep == []
    for model in ("a", "b"):
        n.finished(model, got_first_token=False)
    n.arrive(Pending("r3", "c", 3, 10, 10))
    d = n.decide(3)
    # a 最久沒收到請求，讓位給 c
    assert d.sleep == ["a"] and d.wake == ["c"]
    assert d.notes[-1] == {"event": "make_room", "wake": "c", "evict": ["a"]}


def test_budget_waits_when_everyone_is_busy():
    n = asleep(NaivePolicy(OVER, 2, BUDGET))
    n.arrive(Pending("r1", "a", 1, 10, 10))
    n.arrive(Pending("r2", "b", 2, 10, 10))
    n.decide(2)
    n.arrive(Pending("r3", "c", 3, 10, 10))
    d = n.decide(3)
    # a、b 都還有請求在跑，不能讓位，c 先等
    assert d.wake == [] and d.sleep == [] and n.want_wake == {"c": 3}
    n.finished("b", got_first_token=False)
    d = n.decide(4)
    assert d.sleep == ["b"] and d.wake == ["c"]


# 連續醒著的時間上限（#112）：a、b 在 t=2 醒來且一直有請求，c 在 t=3 開始等，上限 10 秒
CAPPED = MemoryBudget(usable_bytes=22 * GiB, overhead_bytes=1 * GiB, max_awake_s=10)
POLICIES = {
    "naive": lambda: NaivePolicy(OVER, 2, CAPPED),
    "author": lambda: AuthorPolicy(OVER, 2, CAPPED),
    "paper": lambda: PaperPolicy(OVER, 2, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1,
                                 placement_period_s=1000, memory=CAPPED),
}


def busy_ab_waiting_c(policy):
    asleep(policy)
    policy.arrive(Pending("r1", "a", 1, 10, 10))
    policy.arrive(Pending("r2", "b", 2, 10, 10))
    policy.decide(2)
    policy.arrive(Pending("r3", "c", 3, 10, 10))
    return policy


@pytest.mark.parametrize("name", POLICIES)
def test_max_awake_holds_expired_model_then_swaps_after_drain(name):
    p = busy_ab_waiting_c(POLICIES[name]())
    p.arrive(Pending("r4", "a", 5, 10, 10))
    d = p.decide(5)
    # 還沒滿 10 秒：照舊不能讓位，a 的新請求照送
    assert "r4" in d.dispatch and d.wake == [] and p.held == set()
    p.finished("a", got_first_token=False)  # r1 做完，a 手上還有 r4
    p.arrive(Pending("r5", "a", 12.5, 10, 10))
    d = p.decide(12.5)
    # a 醒滿 10 秒、c 在等：暫停送 a 的新請求，但 r4 還在跑，先不換
    assert p.held == {"a"} and "r5" not in d.dispatch and d.sleep == [] and d.wake == []
    p.finished("a", got_first_token=False)  # r4 做完
    d = p.decide(13)
    assert d.sleep == ["a"] and d.wake == ["c"]
    assert d.notes[-1] == {"event": "make_room", "wake": "c", "evict": ["a"], "expired": ["a"]}
    # a 還有沒送的 r5，排到隊伍最後等下次醒；r5 下一輪送出，等 a 醒來才轉給後端
    assert p.want_wake == {"a": 13} and p.awake_since["c"] == 13
    d = p.decide(13.1)
    # 換 a 在等，b 也醒滿 10 秒了，輪到 b 暫停
    assert d.dispatch == ["r5"] and p.held == {"b"}


def test_max_awake_does_not_hold_when_nobody_waits():
    n = asleep(NaivePolicy(OVER, 2, CAPPED))
    n.arrive(Pending("r1", "a", 1, 10, 10))
    n.decide(1)
    n.arrive(Pending("r2", "a", 50, 10, 10))
    d = n.decide(50)
    assert d.dispatch == ["r2"] and n.held == set()


def test_max_awake_only_holds_models_whose_leave_makes_room():
    # 卡上可用 22 GiB：big 佔 20、s1 和 s2 各佔 5。s1 在 t=1 醒、s2 在 t=4 醒，都一直有請求，big 在等
    specs = [ModelSpec("big", 0, 19 * GiB, 28672, 2048), ModelSpec("s1", 0, 4 * GiB, 28672, 2048),
             ModelSpec("s2", 0, 4 * GiB, 28672, 2048)]
    n = asleep(NaivePolicy(specs, 2, CAPPED))
    n.arrive(Pending("r1", "s1", 1, 10, 10))
    n.decide(1)
    n.arrive(Pending("r2", "s2", 4, 10, 10))
    n.decide(4)
    n.arrive(Pending("r3", "big", 5, 10, 10))
    n.decide(11.5)
    # 只有 s1 滿 10 秒，但只讓 s1 下來還是放不下 big，暫停它也沒用，所以不暫停
    assert n.held == set()
    n.decide(14.5)
    assert n.held == {"s1", "s2"}


# 照熱度讓位（#150）：a、b 在 t=1、2 醒來，各一個請求還在跑；c 在 t=3 一次來 count 個請求。每個請求 20 個 token
def hot_c(threshold: float, count: int) -> HeatPolicy:
    h = asleep(HeatPolicy(OVER, 2, BUDGET, threshold=threshold))
    h.arrive(Pending("a1", "a", 1, 10, 10))
    h.decide(1)
    h.arrive(Pending("b1", "b", 2, 10, 10))
    h.decide(2)
    for i in range(count):
        h.arrive(Pending(f"c{i}", "c", 3, 10, 10))
    return h


def test_heat_holds_colder_model_then_swaps_after_drain_without_losing_requests():
    h = hot_c(0.2, 3)
    d = h.decide(3)
    # c 熱度 2.0 > a、b 的 0.67 × 1.2：一樣冷的 a、b 裡先換醒得早的 a，b 照常送
    assert h.heat == {"a": 20 / 30, "b": 20 / 30, "c": 2.0}
    assert h.held == {"a"} and d.sleep == [] and d.wake == []
    # 跟 naive 一樣，c 的請求先交給 router，等 c 醒來才轉給後端
    assert d.dispatch == ["c0", "c1", "c2"]
    h.arrive(Pending("a2", "a", 3.5, 10, 10))
    h.arrive(Pending("b2", "b", 3.5, 10, 10))
    d = h.decide(3.5)
    # a 熱度升到 1.33，c 的 2.0 仍超過 1.33 × 1.2：暫停中的 a 不收新請求，a2 留在 router 排隊
    assert d.dispatch == ["b2"] and "a2" in h.pending
    h.finished("a", got_first_token=False)  # a1 做完
    d = h.decide(4)
    assert d.sleep == ["a"] and d.wake == ["c"]
    assert d.notes[-1] == {"event": "make_room", "wake": "c", "evict": ["a"], "preempted": ["a"],
                           "heat": {"c": 2.0, "a": 1.3}}
    assert h.want_wake == {"a": 4} and "a2" in h.pending
    # a 睡了就不再暫停，a2 交給 router 等 a 醒來。a 熱度 1.33 沒有比 b 的 1.33 高出 20%，不搶 b
    d = h.decide(4.1)
    assert d.dispatch == ["a2"] and h.pending == {} and h.held == set() and d.wake == []
    # b 手上的請求都做完後讓位給 a
    for _ in range(2):
        h.finished("b", got_first_token=False)
    d = h.decide(5)
    assert d.sleep == ["b"] and d.wake == ["a"]


def test_heat_threshold_must_be_exceeded():
    # c 熱度 1.33，正好是 a、b 的 0.67 × 2，門檻 100% 要「超過」才換，不暫停
    h = hot_c(1.0, 2)
    assert h.decide(3).wake == [] and h.held == set()
    h = hot_c(0.5, 2)
    h.decide(3)
    assert h.held == {"a"}


def test_heat_only_counts_past_window():
    h = HeatPolicy(OVER, 2, BUDGET, threshold=0.2)
    h.arrive(Pending("r1", "a", 0, 10, 10))
    h.arrive(Pending("r2", "a", 20, 10, 10))
    h.arrive(Pending("r3", "a", 40, 10, 10))
    # 算 t=25 的熱度時 r3 還沒到，不能算進去
    assert h.heat_at(25)["a"] == 40 / 30
    # 30 秒前到的 r1 已經不在視窗內
    assert h.heat_at(30)["a"] == 20 / 30
    assert h.heat_at(45)["a"] == 40 / 30


def test_heat_cools_down_and_stops_preempting():
    h = hot_c(0.5, 3)
    h.decide(3)
    assert h.held == {"a"}
    # 都沒新請求：t=33 時 c 的請求已經在 30 秒以外，熱度 0，不再搶 a
    h.decide(33)
    assert h.heat["c"] == 0 and h.held == set()


def test_heat_wakes_hottest_waiter_first():
    h = asleep(HeatPolicy(OVER, 2, MemoryBudget(usable_bytes=11 * GiB, overhead_bytes=1 * GiB), threshold=0.2))
    h.arrive(Pending("a1", "a", 1, 10, 10))
    h.arrive(Pending("b1", "b", 2, 10, 10))
    h.arrive(Pending("b2", "b", 2, 10, 10))
    # 只放得下一個：a 先等，但 b 比較熱，先叫醒 b
    assert h.decide(2).wake == ["b"]


def test_make_policy_heat_needs_threshold_and_budget():
    assert isinstance(make_policy("heat", OVER, 2, BUDGET, heat_threshold=0.2), HeatPolicy)
    for memory, threshold in ((BUDGET, None), (None, 0.2), (CAPPED, 0.2)):
        with pytest.raises(ValueError):
            make_policy("heat", OVER, 2, memory, heat_threshold=threshold)
    with pytest.raises(ValueError):
        make_policy("naive", OVER, 2, BUDGET, heat_threshold=0.2)


def test_router_wakes_only_after_make_room_sleep_finishes(tmp_path):
    calls = []

    async def chat(request):
        payload = await request.json()
        calls.append(("chat", payload["model"]))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"data: [DONE]\n\n")
        return resp

    def power(model):
        async def handler(request):
            calls.append((request.path + "-start", model))
            await asyncio.sleep(0.2 if request.path == "/sleep" else 0)
            calls.append((request.path + "-end", model))
            return web.json_response({})
        return handler

    async def run():
        runners, backends = [], {}
        for i, spec in enumerate(OVER):
            app = web.Application()
            app.router.add_post("/v1/chat/completions", chat)
            app.router.add_post("/sleep", power(spec.name))
            app.router.add_post("/wake_up", power(spec.name))
            runner = web.AppRunner(app)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 18320 + i).start()
            runners.append(runner)
            backends[spec.name] = f"http://127.0.0.1:{18320 + i}"
        policy = NaivePolicy(OVER, 2, BUDGET)
        policy.awake["c"] = False  # a、b 醒著且閒置，c 在睡
        router = Router(policy, backends, tmp_path / "events.jsonl")
        r_runner = web.AppRunner(router.app())
        await r_runner.setup()
        await web.TCPSite(r_runner, "127.0.0.1", 18329).start()
        try:
            async with aiohttp.ClientSession() as s:
                body = {"model": "c", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 5,
                        "stream": True}
                async with s.post("http://127.0.0.1:18329/v1/chat/completions", json=body) as r:
                    await r.text()
        finally:
            await r_runner.cleanup()
            for runner in runners:
                await runner.cleanup()

    asyncio.run(run())
    # a、b 都從沒收到請求，名字排前面的 a 讓位；a 睡完才叫醒 c，c 醒了才轉送
    assert calls == [("/sleep-start", "a"), ("/sleep-end", "a"), ("/wake_up-start", "c"), ("/wake_up-end", "c"),
                     ("chat", "c")]


def test_router_never_overlaps_power_calls_on_same_gpu(tmp_path):
    calls = []

    def power(model):
        async def handler(request):
            calls.append((request.path + "-start", model))
            await asyncio.sleep(0.2 if request.path == "/wake_up" else 0)
            calls.append((request.path + "-end", model))
            return web.json_response({})
        return handler

    async def run():
        runners, backends = [], {}
        for i, spec in enumerate(OVER):
            app = web.Application()
            app.router.add_post("/sleep", power(spec.name))
            app.router.add_post("/wake_up", power(spec.name))
            runner = web.AppRunner(app)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 18340 + i).start()
            runners.append(runner)
            backends[spec.name] = f"http://127.0.0.1:{18340 + i}"
        router = Router(NaivePolicy(OVER, 2, BUDGET), backends, tmp_path / "events.jsonl")
        await router.start()
        try:
            router.power("c", "wake")
            await asyncio.sleep(0.05)  # c 喚醒到一半
            router.power("b", "sleep")
            await asyncio.gather(*router.power_tasks)
        finally:
            await router.stop()
            for runner in runners:
                await runner.cleanup()

    asyncio.run(run())
    # #107：b 的休眠若跟 c 的喚醒重疊，vLLM 會看到整張卡記憶體變少而掛掉，所以要等 c 醒完
    assert calls == [("/wake_up-start", "c"), ("/wake_up-end", "c"), ("/sleep-start", "b"), ("/sleep-end", "b")]


def test_router_does_not_reuse_connection_idle_long_enough_for_vllm_to_close(tmp_path):
    # 模擬 vLLM 剛好把閒置連線關掉：每條連線只回第一個要求，之後收到的要求不回、直接斷線
    async def backend(reader, writer):
        served = False
        while await reader.readuntil(b"\r\n\r\n"):
            if served:
                break
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}")
            await writer.drain()
            served = True
        writer.close()

    async def run():
        server = await asyncio.start_server(backend, "127.0.0.1", 18350)
        router = Router(NaivePolicy(OVER, 2, BUDGET), {s.name: "http://127.0.0.1:18350" for s in OVER},
                        tmp_path / "events.jsonl")
        await router.start()
        try:
            router.power("a", "sleep")
            await asyncio.gather(*router.power_tasks)
            await asyncio.sleep(2.2)  # 閒置超過 2 秒：router 該開新連線。改回 aiohttp 預設的 15 秒，這裡會重用舊連線而失敗
            router.power("a", "sleep")
            await asyncio.gather(*router.power_tasks)
        finally:
            await router.stop()
            server.close()
            await server.wait_closed()

    asyncio.run(run())
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["ok"] for e in events if e["event"] == "sleep"] == [True, True]


# 搬卡（#114）：a、b 都在卡 0，b 在卡 1 有備份。a、b 流量都很大，Algorithm 1 會建議把 b 搬到空的卡 1
MIGRATE = [ModelSpec("a", 0, 10 * GiB, 28672, 2048), ModelSpec("b", 0, 10 * GiB, 28672, 2048, backup_gpu=1)]


def migrating(**kw) -> PaperPolicy:
    p = PaperPolicy(MIGRATE, 2, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1,
                    placement_period_s=10, **kw)
    p.token_log.extend([(0, "a", 300000), (0, "b", 200000)])
    p.decide(0)  # 第一輪只排下次放置的時間
    return p


def test_paper_migrates_idle_model_to_backup_gpu():
    p = migrating()
    d = p.decide(10)
    assert d.migrate == [("b", 0, 1)]
    assert d.sleep == ["b"]  # 原卡那份醒著就先休眠，變成下次搬回來的備份
    assert (p.specs["b"].gpu, p.specs["b"].backup_gpu) == (1, 0)
    assert not p.awake["b"] and d.wake == []  # 沒有請求就不急著在新卡喚醒
    # 搬過去以後 Algorithm 1 不會再建議搬回來
    assert p.decide(20).migrate == []


def test_paper_does_not_migrate_below_threshold():
    p = migrating(migration_threshold=1e9)
    assert p.decide(10).migrate == []
    assert p.specs["b"].gpu == 0


def test_paper_does_not_migrate_model_with_requests_in_flight():
    p = migrating()
    p.arrive(Pending("r1", "b", 9, 10, 10))
    p.decide(9)  # r1 送出，還沒做完
    d = p.decide(10)
    assert d.migrate == [] and p.specs["b"].gpu == 0
    assert {"event": "migrate_skipped", "model": "b", "reason": "busy"} in d.notes


def test_paper_moves_waiting_requests_and_wakes_on_new_gpu_within_budget():
    p = migrating(memory=BUDGET)
    p.awake.update(a=True, b=False)
    p.arrive(Pending("r1", "b", 9.9, 50000, 10))  # 太長、來不及，留在佇列
    d = p.decide(10)
    assert d.migrate == [("b", 0, 1)]
    assert [r.request_id for r in p.queues[1].pending] == ["r1"] and p.queues[0].pending == []
    assert d.wake == ["b"] and d.sleep == []  # 在新卡喚醒，不用叫卡 0 的 a 讓位


def test_paper_without_backup_keeps_original_algorithm():
    p = PaperPolicy(OVER, 2, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1)
    assert not p.can_migrate and p._allowed_gpus(p.specs["a"]) is None


def test_only_paper_accepts_backups():
    with pytest.raises(ValueError):
        make_policy("naive", MIGRATE, 2)


def test_cancel_drops_waiting_request_and_pending_wake():
    for policy in (NaivePolicy(OVER, 2, BUDGET), AuthorPolicy(OVER, 2, BUDGET),
                   PaperPolicy(OVER, 2, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1,
                               memory=BUDGET)):
        p = asleep(policy)
        p.arrive(Pending("r1", "a", 0, 10, 10))
        assert p.cancel("r1") and "a" not in p.want_wake
        assert not p.cancel("r1")  # 已經不在了
        d = p.decide(0)
        assert d.dispatch == [] and d.wake == []


def test_rejected_after_dispatch_does_not_wake_then_evict_itself():
    # GPU4 上 #129 的情況：c 的請求已送出、在等喚醒時被拒絕，c 卻還留在等喚醒的名單。
    # 同一輪 c 先醒、又被 d 選去讓位，router 先休眠再喚醒，結果 c、d 都醒著，超過預算爆記憶體
    n = asleep(NaivePolicy(OVER + [ModelSpec("d", 0, 10 * GiB, 28672, 2048)], 2, BUDGET))
    n.arrive(Pending("r1", "a", 1, 10, 10))
    n.arrive(Pending("r2", "b", 2, 10, 10))
    n.decide(2)
    n.arrive(Pending("r3", "c", 3, 10, 10))
    assert n.decide(3).dispatch == ["r3"] and "c" in n.want_wake  # 先送出，c 沒位子還在等
    n.finished("c", got_first_token=False)  # router 等太久，拒絕 r3
    assert "c" not in n.want_wake
    n.finished("a", got_first_token=False)
    n.arrive(Pending("r4", "d", 4, 10, 10))
    d = n.decide(4)
    assert d.sleep == ["a"] and d.wake == ["d"]


def fake_backend(calls, tag, *, wake_s=0.0):
    async def chat(request):
        calls.append(("chat", tag))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def power(request):
        calls.append((request.path, tag))
        if request.path == "/wake_up":
            await asyncio.sleep(wake_s)
        return web.json_response({})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/sleep", power)
    app.router.add_post("/wake_up", power)
    return app


async def serve_apps(apps: dict[int, web.Application]) -> list[web.AppRunner]:
    runners = []
    for port, app in apps.items():
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        runners.append(runner)
    return runners


CHAT = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 5, "stream": True}


def test_router_migrate_sleeps_old_copy_then_serves_from_backup(tmp_path):
    calls = []

    async def run():
        runners = await serve_apps({18360: fake_backend(calls, "a@0"), 18361: fake_backend(calls, "b@0"),
                                    18362: fake_backend(calls, "b@1")})
        policy = PaperPolicy(MIGRATE, 2, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1,
                             placement_period_s=0.05)
        policy.token_log.extend([(0, "a", 300000), (0, "b", 200000)])
        router = Router(policy, {"a": "http://127.0.0.1:18360", "b": "http://127.0.0.1:18361"},
                        tmp_path / "events.jsonl", backups={"b": "http://127.0.0.1:18362"})
        runners += await serve_apps({18363: router.app()})
        try:
            for _ in range(100):  # 等 Algorithm 1 跑完、搬完
                await asyncio.sleep(0.02)
                if router.backends["b"].endswith("18362") and not router.power_tasks:
                    break
            async with aiohttp.ClientSession() as s:
                async with s.post("http://127.0.0.1:18363/v1/chat/completions", json=dict(CHAT, model="b")) as r:
                    status = r.status
                    await r.text()
        finally:
            for runner in reversed(runners):
                await runner.cleanup()
        return status

    assert asyncio.run(run()) == 200
    # 原卡那份休眠，請求來了叫醒新卡那份，再送到新卡
    assert calls == [("/sleep", "b@0"), ("/wake_up", "b@1"), ("chat", "b@1")]
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["from"], e["to"]) for e in events if e["event"] == "migrate"] == [(0, 1)]


def test_router_rejects_request_that_waits_too_long(tmp_path):
    calls = []

    async def run():
        runners = await serve_apps({18370: fake_backend(calls, "be", wake_s=1.0)})
        policy = PaperPolicy(SPECS, 2, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB, tpot_slo_s=0.1)
        policy.awake["small-0"] = False
        router = Router(policy, {s.name: "http://127.0.0.1:18370" for s in SPECS}, tmp_path / "events.jsonl",
                        reject_after_s=0.2)
        runners += await serve_apps({18371: router.app()})
        statuses = []
        try:
            async with aiohttp.ClientSession() as s:
                # 喚醒要 1 秒：送出了，但等喚醒時超過 0.2 秒
                async with s.post("http://127.0.0.1:18371/v1/chat/completions",
                                  json=dict(CHAT, model="small-0")) as r:
                    statuses.append(r.status)
                # prompt 太長，2 秒內做不完，paper 先不送：在佇列裡超過 0.2 秒
                long = dict(CHAT, model="large-0", messages=[{"role": "user", "content": "Hello " * 100000}])
                async with s.post("http://127.0.0.1:18371/v1/chat/completions", json=long) as r:
                    statuses.append(r.status)
                await asyncio.gather(*router.power_tasks)
        finally:
            for runner in reversed(runners):
                await runner.cleanup()
        return statuses, policy

    statuses, policy = asyncio.run(run())
    assert statuses == [503, 503]
    assert ("chat", "be") not in calls
    assert policy.active == {"large-0": 0, "small-0": 0} and policy.pending == {}
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["stage"] for e in events if e["event"] == "reject"] == ["wake", "queue"]


def test_load_specs_pairs_backup_with_its_model():
    from router.__main__ import load_specs
    m7 = "Qwen/Qwen2.5-7B-Instruct"
    eps = {"models": [{"name": "a", "model": m7, "gpu": 0, "url": "u0"},
                      {"name": "a.b", "model": m7, "gpu": 1, "url": "u1", "backup_of": "a"}]}
    specs, backends, backups = load_specs(eps)
    assert [(s.name, s.gpu, s.backup_gpu) for s in specs] == [("a", 0, 1)]
    assert backends == {"a": "u0"} and backups == {"a": "u1"}
    for bad in (dict(gpu=0), dict(model="Qwen/Qwen2.5-3B-Instruct"), dict(backup_of="nope")):
        with pytest.raises(ValueError):
            load_specs({"models": [eps["models"][0], dict(eps["models"][1], **bad)]})


def test_router_rejects_and_aborts_request_without_first_token_in_time(tmp_path):
    seen = []

    async def slow_chat(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)  # vLLM 先回標頭，第一個字晚到
        try:
            await asyncio.sleep(0.6)
            await resp.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            await resp.write(b"data: [DONE]\n\n")
            seen.append("finished")
        except (ConnectionResetError, asyncio.CancelledError):
            seen.append("aborted")
        return resp

    async def run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", slow_chat)
        runners = await serve_apps({18380: app})
        policy = NaivePolicy(SPECS, 2)
        router = Router(policy, {s.name: "http://127.0.0.1:18380" for s in SPECS}, tmp_path / "events.jsonl",
                        reject_after_s=0.2)
        runners += await serve_apps({18381: router.app()})
        try:
            async with aiohttp.ClientSession() as s:
                async with s.post("http://127.0.0.1:18381/v1/chat/completions",
                                  json=dict(CHAT, model="small-0")) as r:
                    status = r.status
            await asyncio.sleep(0.8)  # 等後端那邊發現連線斷了
        finally:
            for runner in reversed(runners):
                await runner.cleanup()
        return status, policy

    status, policy = asyncio.run(run())
    assert status == 503 and seen == ["aborted"]
    assert policy.active["small-0"] == 0 and policy.waiting_first_token["small-0"] == 0
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["stage"] for e in events if e["event"] == "reject"] == ["first_token"]


# ---- #173：喚醒前看實際記憶體、閒置還快取 ----

def test_defer_wake_retries_only_after_retry_time():
    n = asleep(NaivePolicy(OVER, 2, BUDGET))
    n.arrive(Pending("r1", "a", 1, 10, 10))
    d = n.decide(1)
    assert d.wake == ["a"] and d.dispatch == ["r1"]
    n.defer_wake("a", 1, retry_s=1.0)  # router 發現卡上實際放不下
    assert not n.awake["a"] and "a" in n.want_wake
    assert n.decide(1.5).wake == []  # 還沒到重試時間
    assert n.decide(2.0).wake == ["a"]


def test_defer_wake_without_requests_does_not_requeue():
    n = asleep(NaivePolicy(OVER, 2, BUDGET))
    n.arrive(Pending("r1", "a", 1, 10, 10))
    n.decide(1)
    n.finished("a", got_first_token=False)  # 等喚醒時被拒絕
    n.defer_wake("a", 1, retry_s=1.0)
    assert not n.awake["a"] and "a" not in n.want_wake
    assert n.decide(3).wake == []


def mem_backend(calls, tag, state, *, freed_gib=0.0):
    """假的 vLLM：記下 /sleep、/wake_up、/collective_rpc；release 會讓 state["free"] 多出 freed_gib。"""
    app = fake_backend(calls, tag)

    async def rpc(request):
        payload = await request.json()
        calls.append(("rpc-" + payload["method"], tag))
        state["free"] += int(freed_gib * GiB)
        return web.json_response({"results": [{"before": {"reserved_mib": 1024 * (2 + freed_gib)},
                                               "after": {"reserved_mib": 2048}}]})

    app.router.add_post("/collective_rpc", rpc)
    return app


def events_of(tmp_path, name):
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [e for e in map(json.loads, lines) if e["event"] == name]


def test_router_releases_awake_neighbour_before_waking_when_memory_is_short(tmp_path):
    calls, state = [], {"free": 8 * GiB}

    async def probe(gpu):
        return state["free"]

    async def run():
        runners = await serve_apps({18380: mem_backend(calls, "a", state, freed_gib=10),
                                    18381: mem_backend(calls, "b", state), 18382: mem_backend(calls, "c", state)})
        policy = NaivePolicy(OVER, 2, BUDGET)
        policy.awake["b"] = policy.awake["c"] = False  # a 醒著（但壓測後快取佔著），b 在睡
        router = Router(policy, {n: f"http://127.0.0.1:{18380 + i}" for i, n in enumerate("abc")},
                        tmp_path / "events.jsonl", wake_margin_bytes=2 * GiB, mem_probe=probe)
        runners += await serve_apps({18383: router.app()})
        try:
            async with aiohttp.ClientSession() as s:
                async with s.post("http://127.0.0.1:18383/v1/chat/completions", json=dict(CHAT, model="b")) as r:
                    status = r.status
                    await r.text()
        finally:
            for runner in reversed(runners):
                await runner.cleanup()
        return status

    assert asyncio.run(run()) == 200
    # b 要 10 + 2 GiB，只剩 8：先叫 a 還快取（多出 10），再叫醒 b
    assert calls == [("rpc-release", "a"), ("/wake_up", "b"), ("chat", "b")]
    [check] = events_of(tmp_path, "mem_check")
    assert check["ok"] and check["released"] == ["a"] and check["free_gib"] == 18 and check["need_gib"] == 12
    [release] = events_of(tmp_path, "release")
    assert release["reason"] == "wake" and release["ok"] and release["freed_gib"] == 10


def test_router_defers_wake_instead_of_failing_when_memory_stays_short(tmp_path):
    calls, state = [], {"free": 5 * GiB}

    async def probe(gpu):
        return state["free"]

    async def run():
        runners = await serve_apps({18390: mem_backend(calls, "a", state), 18391: mem_backend(calls, "b", state),
                                    18392: mem_backend(calls, "c", state)})
        policy = NaivePolicy(OVER, 2, BUDGET)
        policy.awake["b"] = policy.awake["c"] = False
        router = Router(policy, {n: f"http://127.0.0.1:{18390 + i}" for i, n in enumerate("abc")},
                        tmp_path / "events.jsonl", wake_margin_bytes=2 * GiB, wake_retry_s=0.1, mem_probe=probe)
        runners += await serve_apps({18393: router.app()})
        try:
            async with aiohttp.ClientSession() as s:
                request = asyncio.ensure_future(
                    s.post("http://127.0.0.1:18393/v1/chat/completions", json=dict(CHAT, model="b")))
                await asyncio.sleep(0.3)
                deferred = list(calls)
                state["free"] = 20 * GiB  # 別的模型睡了，空出來
                async with await request as r:
                    status = r.status
                    await r.text()
        finally:
            for runner in reversed(runners):
                await runner.cleanup()
        return status, deferred

    status, deferred = asyncio.run(run())
    assert status == 200
    # 放不下時絕不硬叫醒，只叫 a 還快取（沒用）；空出來後下一次重試才叫醒
    assert ("/wake_up", "b") not in deferred and ("rpc-release", "a") in deferred
    assert calls[-2:] == [("/wake_up", "b"), ("chat", "b")]
    checks = events_of(tmp_path, "mem_check")
    assert [c["ok"] for c in checks][-1] is True and not checks[0]["ok"] and len(checks) >= 3


def test_router_releases_idle_model_once_per_idle_period(tmp_path):
    calls, state = [], {"free": 0}

    async def run():
        runners = await serve_apps({18400: mem_backend(calls, "be", state)})
        policy = NaivePolicy(SPECS, 2)
        router = Router(policy, {s.name: "http://127.0.0.1:18400" for s in SPECS}, tmp_path / "events.jsonl",
                        idle_release_s=0.2)
        runners += await serve_apps({18401: router.app()})
        try:
            await asyncio.sleep(0.4)  # 還沒收過請求：不叫
            before_any = list(calls)
            async with aiohttp.ClientSession() as s:
                for _ in range(2):
                    async with s.post("http://127.0.0.1:18401/v1/chat/completions",
                                      json=dict(CHAT, model="small-0")) as r:
                        await r.text()
                    await asyncio.sleep(0.6)  # 閒置 0.2 秒叫一次，之後不再叫
        finally:
            for runner in reversed(runners):
                await runner.cleanup()
        return before_any

    assert asyncio.run(run()) == []
    assert calls == [("chat", "be"), ("rpc-release", "be"), ("chat", "be"), ("rpc-release", "be")]
    assert [e["model"] for e in events_of(tmp_path, "release")] == ["small-0", "small-0"]
    assert all(e["reason"] == "idle" for e in events_of(tmp_path, "release"))
