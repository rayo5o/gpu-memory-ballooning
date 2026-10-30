"""筆電用串流假伺服器，只驗證重播協定與計時，不代表 GPU 效能。"""

import argparse
import asyncio
import json
from pathlib import Path

from aiohttp import web


def create_app(delay_s: float = .02) -> web.Application:
    app = web.Application()

    async def chat(request):
        payload = await request.json()
        prompt = payload["messages"][0]["content"]
        if prompt == "http-error":
            return web.json_response({"error": "測試拒絕"}, status=503)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)

        async def event(data):
            await response.write(("data: " + json.dumps(data) + "\n\n").encode())

        try:
            await event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
            await asyncio.sleep(1 if prompt == "timeout" else delay_s)
            if prompt == "malformed":
                await response.write(b"data: not-json\n\n")
                return response
            await event({"choices": [{"delta": {"content": "hello"}}]})
            if prompt == "truncated":
                return response
            if prompt not in {"single-token", "one-chunk"}:
                await asyncio.sleep(delay_s)
                await event({"choices": [{"delta": {"content": " world"}}]})
            await event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            if prompt != "missing-usage":
                # 刻意使 token 數與文字 chunk 數不同，避免測試把兩者混為一談。
                await event({"choices": [], "usage": {"prompt_tokens": 8,
                              "completion_tokens": 1 if prompt == "single-token" else 4}})
            await response.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, RuntimeError):
            pass  # 客戶端 timeout 後關閉連線。
        return response

    async def health(_):
        return web.json_response({"status": "mock"})

    app.router.add_get("/health", health)
    app.router.add_post("/v1/chat/completions", chat)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--endpoints-out", type=Path, required=True)
    args = parser.parse_args()
    args.endpoints_out.parent.mkdir(parents=True, exist_ok=True)
    args.endpoints_out.write_text(json.dumps({"mode": "mock", "models": [
        {"name": name, "url": f"http://127.0.0.1:{args.port}"} for name in ("small-0", "large-0")
    ]}, indent=2) + "\n", encoding="utf-8")
    web.run_app(create_app(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
