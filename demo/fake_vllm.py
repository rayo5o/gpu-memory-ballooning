"""筆電測 demo 流程用的假 vLLM：/health、/sleep、/wake_up、/v1/chat/completions（串流）。
只驗證流程和畫面，不代表 GPU 效能。同一時間只處理 max_running 個請求，其餘排隊，讓排隊和超時看得出來。

用法：python demo/fake_vllm.py <port> <7B 或 3B>
"""
import asyncio
import json
import sys

from aiohttp import web

port, size = int(sys.argv[1]), sys.argv[2]
WAKE_S = 0.66 if size == "7B" else 0.35
TOKEN_S = 0.02 if size == "7B" else 0.012
state = {"asleep": False}
slots = asyncio.Semaphore(8)


async def health(_):
    return web.json_response({"ok": True})


async def sleep(_):
    await asyncio.sleep(0.3)
    state["asleep"] = True
    return web.Response()


async def wake(_):
    await asyncio.sleep(WAKE_S)
    state["asleep"] = False
    return web.Response()


async def chat(request):
    payload = await request.json()
    if state["asleep"]:
        return web.json_response({"error": "asleep"}, status=500)
    n = min(int(payload.get("max_tokens", 16)), 64)
    async with slots:
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)

        async def ev(d):
            await resp.write(("data: " + json.dumps(d) + "\n\n").encode())

        await asyncio.sleep(0.05)
        await ev({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        for _ in range(n):
            await asyncio.sleep(TOKEN_S)
            await ev({"choices": [{"delta": {"content": "x"}}]})
        await ev({"choices": [{"delta": {}, "finish_reason": "length"}]})
        await ev({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": n}})
        await resp.write(b"data: [DONE]\n\n")
        return resp


app = web.Application()
app.router.add_get("/health", health)
app.router.add_post("/sleep", sleep)
app.router.add_post("/wake_up", wake)
app.router.add_post("/v1/chat/completions", chat)
web.run_app(app, host="127.0.0.1", port=port, print=None)
