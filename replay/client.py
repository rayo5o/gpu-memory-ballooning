"""OpenAI chat/completions 串流重播；客戶端採開迴路且不自動重試。"""

import asyncio
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit

import aiohttp

from .trace import TraceRequest, finite, integer, text


@dataclass(frozen=True)
class Endpoint:
    url: str
    served_model: str

    def __post_init__(self) -> None:
        parsed = urlsplit(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("endpoint url 必須是沒有內嵌帳密的 http/https 網址")
        if parsed.query or parsed.fragment:
            raise ValueError("endpoint url 不接受 query 或 fragment")
        if parsed.path.rstrip("/") not in {"", "/v1"}:
            raise ValueError("endpoint url 應為伺服器根網址或 /v1")
        text(self.served_model, "served_model")

    @property
    def chat_url(self) -> str:
        base = self.url.rstrip("/")
        return base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")


def parse_endpoints(data: dict) -> dict[str, Endpoint]:
    """直接讀 launch/launch.py 產生的 {mode, models:[{name,url,...}]}。"""
    if not isinstance(data, dict) or not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError("endpoints 必須包含非空 models 清單")
    endpoints = {}
    for item in data["models"]:
        if not isinstance(item, dict):
            raise ValueError("endpoints.models 每項必須是 object")
        name = text(item.get("name"), "endpoint name")
        if name in endpoints:
            raise ValueError(f"endpoint name 重複：{name}")
        endpoints[name] = Endpoint(text(item.get("url"), "endpoint url"), item.get("served_model", name))
    return endpoints


@dataclass
class Result:
    request_id: str
    model: str
    scheduled_s: float
    status: str
    ttft_slo_s: float | None
    tpot_slo_s: float | None
    requested_max_tokens: int = 0
    trace_prompt_tokens: int | None = None
    sent_s: float | None = None
    dispatch_lag_s: float | None = None
    http_status: int | None = None
    ttft_s: float | None = None
    ttft_from_arrival_s: float | None = None
    latency_s: float | None = None
    latency_from_arrival_s: float | None = None
    output_tokens: int | None = None
    input_tokens: int | None = None
    stream_chunks: int = 0
    tpot_s: float | None = None
    ttft_met: bool | None = None
    tpot_met: bool | None = None
    error: str | None = None


def new_result(request: TraceRequest, scheduled: float, status: str) -> Result:
    return Result(request.request_id, request.model, scheduled, status,
                  request.ttft_slo_s, request.tpot_slo_s,
                  requested_max_tokens=request.max_tokens, trace_prompt_tokens=request.prompt_tokens,
                  ttft_met=False if request.ttft_slo_s is not None else None,
                  tpot_met=False if request.tpot_slo_s is not None else None)


async def sse_events(response):
    """逐行解出 SSE 事件，支援 CRLF、註解及多個 data 行。"""
    lines = []
    size = 0
    async for raw in response.content:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if lines:
                yield "\n".join(lines)
            lines, size = [], 0
        elif line.startswith("data:"):
            value = line[5:].removeprefix(" ")
            size += len(value)
            if size > 8 * 1024 * 1024:
                raise ValueError("單一 SSE 事件超過 8 MiB")
            lines.append(value)
    if lines:
        yield "\n".join(lines)


def usage_count(value):
    return value if type(value) is int and value >= 0 else None


async def send_request(session, request, endpoint, origin, scheduled, *, api_key=None, ignore_eos=False):
    loop = asyncio.get_running_loop()
    started = loop.time()
    result = new_result(request, scheduled, "protocol_error")
    result.sent_s = started - origin
    result.dispatch_lag_s = max(0, result.sent_s - scheduled)
    payload = {"model": endpoint.served_model, "messages": [{"role": "user", "content": request.prompt}],
               "max_tokens": request.max_tokens, "temperature": 0, "n": 1,
               "stream": True, "stream_options": {"include_usage": True}}
    if ignore_eos:
        payload["ignore_eos"] = True
    headers = {"X-Request-Id": request.request_id}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    first = last = None
    done = False
    try:
        async with session.post(endpoint.chat_url, json=payload, headers=headers, allow_redirects=False) as response:
            result.http_status = response.status
            if response.status != 200:
                result.status = "http_error"
                result.error = f"HTTP {response.status}"
            else:
                if response.content_type != "text/event-stream":
                    raise ValueError("回覆不是 text/event-stream，無法量 TTFT")
                async for event in sse_events(response):
                    if event.strip() == "[DONE]":
                        done = True
                        break
                    data = json.loads(event)
                    if not isinstance(data, dict) or data.get("error"):
                        raise ValueError("SSE 格式錯誤或包含服務端錯誤")
                    usage = data.get("usage") or {}
                    if not isinstance(usage, dict):
                        raise ValueError("usage 格式錯誤")
                    if usage_count(usage.get("completion_tokens")) is not None:
                        result.output_tokens = usage["completion_tokens"]
                    if usage_count(usage.get("prompt_tokens")) is not None:
                        result.input_tokens = usage["prompt_tokens"]
                    choices = data.get("choices", [])
                    if not isinstance(choices, list):
                        raise ValueError("choices 格式錯誤")
                    generated = False
                    for choice in choices:
                        if not isinstance(choice, dict) or not isinstance(choice.get("delta", {}), dict):
                            raise ValueError("delta 格式錯誤")
                        delta = choice.get("delta", {})
                        generated |= any(isinstance(delta.get(k), str) and bool(delta[k])
                                         for k in ("content", "reasoning_content", "reasoning"))
                    if generated:
                        last = loop.time()
                        if first is None:
                            first = last
                        result.stream_chunks += 1
                if not done:
                    raise ValueError("串流在 [DONE] 前中斷")
                if first is None:
                    raise ValueError("串流沒有產生文字")
                if result.output_tokens == 0:
                    raise ValueError("有文字但 completion_tokens 為 0")
                result.status = "ok"
    except (asyncio.TimeoutError, TimeoutError):
        result.status, result.error = "timeout", "超過請求總時間上限"
    except aiohttp.ClientError as exc:
        result.status, result.error = "network_error", type(exc).__name__
    except (ValueError, UnicodeError, TypeError, KeyError) as exc:
        result.status, result.error = "protocol_error", str(exc)[:300]
    finished = loop.time()
    result.latency_s = finished - started
    result.latency_from_arrival_s = finished - origin - scheduled
    if first is not None:
        result.ttft_s = first - started
        result.ttft_from_arrival_s = first - origin - scheduled
    if result.status == "ok":
        # SSE chunk 可能含多個 token，不能把 chunk 數當作 token 數。
        if result.output_tokens is not None and result.output_tokens > 1 and result.stream_chunks > 1:
            result.tpot_s = (last - first) / (result.output_tokens - 1)
        if request.ttft_slo_s is not None:
            result.ttft_met = result.ttft_from_arrival_s <= request.ttft_slo_s
        if request.tpot_slo_s is not None:
            # 單 token 沒有後續 token，無法評估 TPOT，保留 null 而非假造 0。
            result.tpot_met = None if result.tpot_s is None else result.tpot_s <= request.tpot_slo_s
    return result


async def replay(
    requests: list[TraceRequest], endpoints: dict[str, Endpoint], *, time_scale: float = 1,
    max_inflight: int = 128, timeout_s: float = 120, api_key: str | None = None,
    ignore_eos: bool = False, on_result: Callable[[Result], None] | None = None,
) -> tuple[list[Result], float]:
    """按 trace 的 arrival_s * time_scale 發送；滿載時記錄 client_overload，不挪後流量。"""
    finite(time_scale, "time_scale", positive=True)
    finite(timeout_s, "timeout_s", positive=True)
    integer(max_inflight, "max_inflight", 1)
    if not requests or len({r.request_id for r in requests}) != len(requests):
        raise ValueError("請求不能空白或有重複 request_id")
    missing = {r.model for r in requests} - endpoints.keys()
    if missing:
        raise ValueError(f"找不到模型 endpoint：{sorted(missing)}")
    if any(not math.isfinite(r.arrival_s * time_scale) for r in requests):
        raise ValueError("縮放後的 arrival_s 必須是有限數值")
    loop = asyncio.get_running_loop()
    origin = loop.time()
    results = []
    tasks = set()

    def record(result):
        results.append(result)
        if on_result:
            on_result(result)

    async def send(session, req, scheduled):
        result = await send_request(session, req, endpoints[req.model], origin, scheduled,
                                    api_key=api_key, ignore_eos=ignore_eos)
        record(result)

    connector = aiohttp.TCPConnector(limit=max_inflight)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s), connector=connector,
                                     trust_env=False) as session:
        try:
            for req in sorted(requests, key=lambda r: r.arrival_s):
                scheduled = req.arrival_s * time_scale
                await asyncio.sleep(max(0, origin + scheduled - loop.time()))
                completed = {task for task in tasks if task.done()}
                for task in completed:
                    task.result()  # 輸出檔失敗等非網路錯誤不能被背景 task 靜默吞掉。
                tasks -= completed
                if len(tasks) >= max_inflight:
                    result = new_result(req, scheduled, "client_overload")
                    result.error = "客戶端已達 max_inflight；本筆未送出"
                    record(result)
                else:
                    tasks.add(asyncio.create_task(send(session, req, scheduled)))
            if tasks:
                await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
    return sorted(results, key=lambda r: (r.scheduled_s, r.request_id)), loop.time() - origin


def percentile(values: list[float], quantile: float):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * quantile
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(results: list[Result], duration_s: float) -> dict:
    def group(rows):
        success = [r for r in rows if r.status == "ok"]
        ttft_eligible = [r for r in rows if r.ttft_slo_s is not None]
        tpot_eligible = [r for r in rows if r.tpot_slo_s is not None]
        summary = {"total": len(rows), "successful": len(success),
                   "status_counts": dict(Counter(r.status for r in rows)),
                   "successful_requests_per_s": len(success) / duration_s if duration_s > 0 else None,
                   "ttft_slo_eligible": len(ttft_eligible), "tpot_slo_eligible": len(tpot_eligible),
                   "ttft_slo_attainment": (sum(r.ttft_met is True for r in ttft_eligible) / len(ttft_eligible)
                                           if ttft_eligible else None),
                   "tpot_slo_attainment": (sum(r.tpot_met is True for r in tpot_eligible) / len(tpot_eligible)
                                           if tpot_eligible and all(r.tpot_met is not None for r in tpot_eligible)
                                           else None),
                   "tpot_slo_attainment_lower_bound": (sum(r.tpot_met is True for r in tpot_eligible)
                                                       / len(tpot_eligible) if tpot_eligible else None),
                   "tpot_unmeasurable": sum(r.tpot_met is None for r in tpot_eligible)}
        for name in ["ttft_s", "ttft_from_arrival_s", "tpot_s", "latency_s", "dispatch_lag_s"]:
            values = [getattr(r, name) for r in success if getattr(r, name) is not None]
            summary[name] = {"count": len(values), "p50": percentile(values, .5),
                             "p95": percentile(values, .95), "p99": percentile(values, .99)}
        return summary
    return {"schema_version": 1, "duration_s": duration_s, "overall": group(results),
            "per_model": {m: group([r for r in results if r.model == m]) for m in sorted({r.model for r in results})}}
