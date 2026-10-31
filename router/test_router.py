import asyncio
import json
import sys
from pathlib import Path

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.policies import AuthorPolicy, ModelSpec, PaperPolicy, Pending  # noqa: E402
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
