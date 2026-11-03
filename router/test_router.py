import asyncio
import json
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.policies import AuthorPolicy, MemoryBudget, ModelSpec, NaivePolicy, PaperPolicy, Pending  # noqa: E402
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
