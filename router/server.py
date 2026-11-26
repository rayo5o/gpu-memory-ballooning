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

喚醒前看實際記憶體（#173，給 wake_margin_bytes 時）：喚醒失敗會留下還不回去的記憶體（#172），所以在同卡的鎖裡、真的叫醒之前，
先問 mem_probe 這張卡還剩多少（預設用 nvidia-smi）。剩下的不到「權重 + wake_margin_bytes」，就叫同卡醒著的模型還快取
（release：經 /collective_rpc 呼叫 torch.cuda.empty_cache，#78），再看一次；還是不夠就不叫醒，交給 policy.defer_wake 稍後再試。
閒置還快取（#173，給 idle_release_s 時）：醒著的模型手上沒有請求、距上次有請求進出超過這麼久，就叫它 release 一次，
下次有請求進出後才會再叫。第一次收到請求之前不叫。release 也在同卡的鎖裡做：它會改變整張卡的剩餘記憶體，跟休眠重疊會出事（#107）。
這兩項都要模型帶 --worker-extension-cls mem_ext.MemExt（experiments/release-idle/mem_ext.py）。
"""

import asyncio
import itertools
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import aiohttp
from aiohttp import web

from .policies import Pending, Policy

MiB = 1024 ** 2
GiB = 1024 ** 3


async def nvidia_smi_free_bytes(gpu: int) -> int | None:
    """問 nvidia-smi 這張卡還剩多少記憶體。查不到回傳 None。"""
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", str(gpu),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(proc.communicate(), 10)
        used, total = (int(x) for x in out.decode().strip().split(","))
    except (OSError, ValueError, asyncio.TimeoutError):
        return None
    return (total - used) * MiB


class Router:
    def __init__(self, policy: Policy, backends: dict[str, str], events_path: Path, *,
                 backups: dict[str, str] | None = None, tick_s: float = 0.02, power_timeout_s: float = 120,
                 reject_after_s: float | None = None, wake_margin_bytes: int | None = None,
                 idle_release_s: float | None = None, wake_retry_s: float = 1.0,
                 mem_probe: Callable[[int], Awaitable[int | None]] = nvidia_smi_free_bytes):
        self.policy = policy
        self.wake_margin_bytes = wake_margin_bytes
        self.idle_release_s = idle_release_s
        self.wake_retry_s = wake_retry_s
        self.mem_probe = mem_probe
        self.last_activity = {name: 0.0 for name in backends}  # 最後一次有請求進來或做完的時間
        self.released = {name: True for name in backends}  # 這次閒置已經 release 過；第一次有請求之前也不叫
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
            if self.idle_release_s is not None:
                self._release_idle()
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
            if action == "wake" and self.wake_margin_bytes is not None and not await self._room_to_wake(model, gpu):
                self.policy.defer_wake(model, self.now(), self.wake_retry_s)
                self.kick.set()
                return
            await self._power_call(model, action, url + path)
            if action == "wake":
                self.released[model] = True  # 剛醒來沒有快取可還，等有請求進出後再算閒置

    async def _room_to_wake(self, model: str, gpu: int) -> bool:
        """卡上真的放得下 model 嗎（#173）。不夠就先叫同卡醒著的模型 release，再看一次。呼叫時已拿著這張卡的鎖。"""
        need = self.policy.specs[model].weight_bytes + self.wake_margin_bytes
        free = await self.mem_probe(gpu)
        released = []
        if free is None or free < need:
            for other in self._awake_on(gpu, exclude=model):
                if await self._release_call(other, self.backends[other], "wake"):
                    released.append(other)
            if released:
                free = await self.mem_probe(gpu)
        ok = free is not None and free >= need
        self.log(event="mem_check", model=model, gpu=gpu, ok=ok, released=released, need_gib=round(need / GiB, 2),
                 free_gib=None if free is None else round(free / GiB, 2))
        return ok

    def _awake_on(self, gpu: int, exclude: str | None = None) -> list[str]:
        """這張卡上真的醒著（喚醒已完成、沒在休眠）的模型。"""
        return [n for n, s in self.policy.specs.items()
                if s.gpu == gpu and n != exclude and self.policy.awake[n] and self.ready[n].is_set()]

    def _release_idle(self) -> None:
        now = self.now()
        for name, spec in self.policy.specs.items():
            if (self.released[name] or not self.policy.awake[name] or not self.ready[name].is_set()
                    or self.policy._busy(name) or now - self.last_activity[name] < self.idle_release_s):
                continue
            self.released[name] = True
            task = asyncio.create_task(self._release_when_idle(name, self.backends[name], spec.gpu))
            self.power_tasks.add(task)
            task.add_done_callback(self.power_tasks.discard)

    async def _release_when_idle(self, model: str, url: str, gpu: int) -> None:
        async with self.power_locks[gpu]:
            # 排隊等鎖的時候可能已經被叫去休眠，或又有請求進來
            if model in self._awake_on(gpu) and not self.policy._busy(model):
                await self._release_call(model, url, "idle")

    async def _release_call(self, model: str, url: str, reason: str) -> bool:
        start = self.now()
        freed = None
        try:
            async with self.session.post(url + "/collective_rpc", json={"method": "release"},
                                         timeout=aiohttp.ClientTimeout(total=60)) as r:
                ok = r.status < 300
                if ok:
                    result = (await r.json()).get("results", [{}])[0]
                    freed = round((result["before"]["reserved_mib"] - result["after"]["reserved_mib"]) / 1024, 2)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, IndexError, TypeError):
            ok = False
        self.log(event="release", model=model, reason=reason, ok=ok, freed_gib=freed,
                 seconds=round(self.now() - start, 4))
        return ok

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
        self._touch(model)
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
            self._touch(model)
        return response

    def _touch(self, model: str) -> None:
        """有請求進出：重新計算閒置時間，下次閒置夠久時再 release。"""
        self.last_activity[model] = self.now()
        self.released[model] = False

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
