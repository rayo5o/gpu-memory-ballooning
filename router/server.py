"""router 的 HTTP 部分：收重播程式送來的請求，交給 policies.py 決定何時送出，再把串流原樣轉給 vLLM。

有請求進來就立刻做一次決策，沒有的話至少每 tick_s 秒做一次（期限、閒置、放置都要靠時間推進）。請求送到休眠中的模型時先喚醒，等喚醒完成才轉送。
同一張卡的休眠、喚醒一次只做一個，照送出的順序：讓位時先睡完、記憶體還出來才叫醒下一個；
vLLM 休眠時會比對整張卡的剩餘記憶體，同卡另一個模型同時在喚醒會讓它以為記憶體變多而整個掛掉（#107）。
每個決策（送出、休眠、喚醒、放置）都寫進 events.jsonl，時間是 router 啟動後的秒數。
"""

import asyncio
import itertools
import json
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from .policies import Pending, Policy


class Router:
    def __init__(self, policy: Policy, backends: dict[str, str], events_path: Path, *,
                 tick_s: float = 0.02, power_timeout_s: float = 120):
        self.policy = policy
        self.backends = {name: url.rstrip("/") for name, url in backends.items()}
        self.tick_s = tick_s
        self.power_timeout_s = power_timeout_s
        self.t0 = time.monotonic()
        self.ids = itertools.count()
        self.release: dict[str, asyncio.Future] = {}
        self.ready = {name: asyncio.Event() for name in backends}
        self.power_locks = {spec.gpu: asyncio.Lock() for spec in policy.specs.values()}  # 同一張卡的休眠、喚醒不重疊
        for name, event in self.ready.items():
            if policy.awake[name]:  # 超賣實驗的模型一開始都在睡，要等第一次喚醒
                event.set()
        self.events = open(events_path, "a", encoding="utf-8")
        self.session: aiohttp.ClientSession | None = None
        self.loop_task: asyncio.Task | None = None
        self.power_tasks: set[asyncio.Task] = set()
        self.kick = asyncio.Event()  # 有新請求就叫醒決策迴圈，不用等到下一個 tick

    def now(self) -> float:
        return time.monotonic() - self.t0

    def log(self, **event) -> None:
        self.events.write(json.dumps({"t": round(self.now(), 4), **event}, ensure_ascii=False) + "\n")
        self.events.flush()

    async def start(self, _app=None) -> None:
        # vLLM 會關掉閒置 5 秒的連線（VLLM_HTTP_TIMEOUT_KEEP_ALIVE），aiohttp 預設卻會重用閒置 15 秒內的連線，
        # 撿到剛被關掉的連線就立刻 ServerDisconnectedError。#118 有休眠要求因此沒送到，router 以為它睡了，
        # 接著喚醒同卡模型就爆記憶體。閒置超過 2 秒就不重用，改開新連線
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                             connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2))
        self.loop_task = asyncio.create_task(self.tick_loop())

    async def stop(self, _app=None) -> None:
        if self.loop_task:
            self.loop_task.cancel()
        await asyncio.gather(*self.power_tasks, return_exceptions=True)
        if self.session:
            await self.session.close()
        self.events.close()

    async def tick_loop(self) -> None:
        while True:
            decision = self.policy.decide(self.now())
            for name in decision.sleep:
                self.power(name, "sleep")
            for name in decision.wake:
                self.power(name, "wake")
            for request_id in decision.dispatch:
                future = self.release.pop(request_id, None)
                if future and not future.done():
                    future.set_result(None)
            if decision.dispatch:
                self.log(event="dispatch", requests=decision.dispatch)
            for note in decision.notes:
                self.log(**note)
            self.kick.clear()
            try:
                await asyncio.wait_for(self.kick.wait(), self.tick_s)
            except asyncio.TimeoutError:
                pass

    def power(self, model: str, action: str) -> None:
        self.ready[model].clear()  # 休眠中或喚醒完成前，請求都要等
        task = asyncio.create_task(self._power(model, action))
        self.power_tasks.add(task)
        task.add_done_callback(self.power_tasks.discard)

    async def _power(self, model: str, action: str) -> None:
        path = "/wake_up" if action == "wake" else "/sleep?level=1"
        # asyncio.Lock 依等待先後放行，task 照建立順序排隊，所以同卡照 power() 的呼叫順序執行
        async with self.power_locks[self.policy.specs[model].gpu]:
            await self._power_call(model, action, path)

    async def _power_call(self, model: str, action: str, path: str) -> None:
        start = self.now()
        try:
            async with self.session.post(self.backends[model] + path,
                                         timeout=aiohttp.ClientTimeout(total=self.power_timeout_s)) as r:
                ok = r.status < 300
        except (aiohttp.ClientError, asyncio.TimeoutError):
            ok = False
        self.log(event=action, model=model, ok=ok, seconds=round(self.now() - start, 4))
        if action == "wake":
            # 喚醒失敗也放行，讓請求自己拿到後端的錯誤，失敗才會被重播程式記下來
            self.ready[model].set()

    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.read()
        payload = json.loads(body)
        model = payload.get("model")
        if model not in self.backends:
            return web.json_response({"error": f"沒有這個模型：{model}"}, status=404)
        prompt = payload["messages"][0]["content"]
        # 流量檔的 prompt 是「Hello」重複 prompt_tokens 次，用字數估 token 數
        item = Pending(f"r{next(self.ids)}", model, self.now(), len(prompt.split()), payload.get("max_tokens", 256))
        future = asyncio.get_running_loop().create_future()
        self.release[item.request_id] = future
        for name in self.policy.arrive(item):
            self.power(name, "wake")
        self.kick.set()
        await future
        await self.ready[model].wait()

        got_first = False
        response = web.StreamResponse()
        try:
            async with self.session.post(self.backends[model] + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"}) as upstream:
                response.set_status(upstream.status)
                response.content_type = upstream.content_type
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if not got_first:
                        got_first = True
                        self.policy.first_token(model)
                    await response.write(chunk)
        except (aiohttp.ClientError, ConnectionResetError) as exc:
            self.log(event="upstream_error", model=model, request=item.request_id, error=type(exc).__name__)
            if not response.prepared:
                return web.json_response({"error": f"後端錯誤：{type(exc).__name__}"}, status=502)
        finally:
            self.policy.finished(model, got_first)
        return response

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "awake": self.policy.awake})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=16 * 1024 ** 2)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/health", self.health)
        app.on_startup.append(self.start)
        app.on_cleanup.append(self.stop)
        return app
