"""router 的 HTTP 部分：收重播程式送來的請求，交給 policies.py 決定何時送出，再把串流原樣轉給 vLLM。

有請求進來就立刻做一次決策，沒有的話至少每 tick_s 秒做一次（期限、閒置、放置都要靠時間推進）。請求送到休眠中的模型時先喚醒，等喚醒完成才轉送。
同一張卡的休眠、喚醒一次只做一個，照送出的順序：讓位時先睡完、記憶體還出來才叫醒下一個；
vLLM 休眠時會比對整張卡的剩餘記憶體，同卡另一個模型同時在喚醒會讓它以為記憶體變多而整個掛掉（#107）。
每個決策（送出、休眠、喚醒、放置、搬卡）都寫進 events.jsonl，時間是 router 啟動後的秒數。

搬卡（#114）：每個有備份的模型有兩個網址，backends 是目前用的那份，backups 是另一張卡上睡著的那份。
policy 決定搬時先叫原卡那份休眠，再對調兩個網址，之後的喚醒和請求都送到新卡那份。
休眠、喚醒要送去哪個網址、排哪張卡的隊，在決定的當下就定好，不會因為之後換網址而送錯。

給 reject_after_s 時，請求從到達算起超過這麼久還沒回第一個字，就回 503（太忙），不再等：
還在 router 排隊的直接取消；已經送進 vLLM 的關掉連線，vLLM 會中止它。回了第一個字之後就照常做完。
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
                 backups: dict[str, str] | None = None, tick_s: float = 0.02, power_timeout_s: float = 120,
                 reject_after_s: float | None = None):
        self.policy = policy
        self.backends = {name: url.rstrip("/") for name, url in backends.items()}
        self.backups = {name: url.rstrip("/") for name, url in (backups or {}).items()}
        self.reject_after_s = reject_after_s
        self.tick_s = tick_s
        self.power_timeout_s = power_timeout_s
        self.t0 = time.monotonic()
        self.ids = itertools.count()
        self.release: dict[str, asyncio.Future] = {}
        self.ready = {name: asyncio.Event() for name in backends}
        gpus = {s.gpu for s in policy.specs.values()} | {s.backup_gpu for s in policy.specs.values()} - {None}
        self.power_locks = {gpu: asyncio.Lock() for gpu in gpus}  # 同一張卡的休眠、喚醒不重疊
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
        # events.jsonl 的時間是啟動後的秒數；記下對應的 Unix 時間，才能跟實驗腳本記的時間對齊
        self.log(event="start", epoch=round(time.time() - self.now(), 3))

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
            for name, _, _ in decision.migrate:  # 搬卡的紀錄在 notes
                self.backends[name], self.backups[name] = self.backups[name], self.backends[name]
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
        # 網址和卡在這裡就定下來：之後搬卡會換掉 backends，但這次休眠要送到原卡那份
        task = asyncio.create_task(self._power(model, action, self.backends[model], self.policy.specs[model].gpu))
        self.power_tasks.add(task)
        task.add_done_callback(self.power_tasks.discard)

    async def _power(self, model: str, action: str, url: str, gpu: int) -> None:
        path = "/wake_up" if action == "wake" else "/sleep?level=1"
        # asyncio.Lock 依等待先後放行，task 照建立順序排隊，所以同卡照 power() 的呼叫順序執行
        async with self.power_locks[gpu]:
            await self._power_call(model, action, url + path)

    async def _power_call(self, model: str, action: str, url: str) -> None:
        start = self.now()
        try:
            async with self.session.post(url,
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
        if not await self._wait_or_reject(item, future):
            return web.json_response({"error": "太忙，請稍後再試"}, status=503)

        got_first = False
        response = web.StreamResponse()
        try:
            async with self.session.post(self.backends[model] + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"}) as upstream:
                chunks = upstream.content.iter_any()
                first = b""
                if upstream.status == 200 and self.reject_after_s is not None:
                    # 先等第一段資料再回標頭，來不及就還能改回 503
                    try:
                        first = await asyncio.wait_for(chunks.__anext__(),
                                                       max(item.arrival_s + self.reject_after_s - self.now(), 0))
                    except StopAsyncIteration:
                        pass
                    except asyncio.TimeoutError:
                        upstream.close()  # 關掉連線，vLLM 會中止這個請求
                        self.log(event="reject", model=model, request=item.request_id, stage="first_token")
                        return web.json_response({"error": "太忙，請稍後再試"}, status=503)
                response.set_status(upstream.status)
                response.content_type = upstream.content_type
                await response.prepare(request)
                if first:
                    got_first = True
                    self.policy.first_token(model)
                    await response.write(first)
                async for chunk in chunks:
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

    async def _wait_or_reject(self, item: Pending, future: asyncio.Future) -> bool:
        """等到可以送進 vLLM 就回傳 True；有設 reject_after_s 且等太久就拒絕、回傳 False。"""
        if self.reject_after_s is None:
            await future
            await self.ready[item.model].wait()
            return True
        deadline = item.arrival_s + self.reject_after_s
        # 不用 wait_for：逾時會取消 future，但決策迴圈可能同一刻剛送出它，那就照常處理
        await asyncio.wait({future}, timeout=max(deadline - self.now(), 0))
        if not future.done():
            self.release.pop(item.request_id, None)
            self.policy.cancel(item.request_id)
            self.log(event="reject", model=item.model, request=item.request_id, stage="queue")
            return False
        try:
            if not self.ready[item.model].is_set():
                await asyncio.wait_for(self.ready[item.model].wait(), max(deadline - self.now(), 0))
        except asyncio.TimeoutError:
            self.policy.finished(item.model, False)  # 已算成送出，退回去
            self.log(event="reject", model=item.model, request=item.request_id, stage="wake")
            return False
        return True

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "awake": self.policy.awake})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=16 * 1024 ** 2)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/health", self.health)
        app.on_startup.append(self.start)
        app.on_cleanup.append(self.stop)
        return app
