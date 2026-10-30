"""Prism §6.2 Algorithm 2；只處理同一 GPU 當下已到達且尚未送入引擎的請求。"""

import heapq
from dataclasses import dataclass
from typing import Iterable

from .placement import identity, number


@dataclass(frozen=True)
class Request:
    request_id: str
    model_id: str
    arrival_s: float
    prompt_tokens: int
    prefill_tokens_per_s: float
    ttft_slo_s: float

    def __post_init__(self) -> None:
        identity(self.request_id, "request_id")
        identity(self.model_id, "model_id")
        number(self.arrival_s, "arrival_s")
        if type(self.prompt_tokens) is not int or self.prompt_tokens < 0:
            raise ValueError("prompt_tokens 必須是非負整數")
        number(self.prefill_tokens_per_s, "prefill_tokens_per_s", positive=True)
        number(self.ttft_slo_s, "ttft_slo_s", positive=True)
        number(self.deadline_s, "deadline_s")
        number(self.prefill_s, "prefill_s")

    @property
    def deadline_s(self) -> float:
        return self.arrival_s + self.ttft_slo_s

    @property
    def prefill_s(self) -> float:
        return self.prompt_tokens / self.prefill_tokens_per_s


@dataclass(frozen=True)
class RequestPlan:
    accepted: tuple[Request, ...]
    deferred: tuple[Request, ...]
    future: tuple[Request, ...]
    predicted_finish_s: dict[str, float]


def schedule_requests(
    requests: Iterable[Request], *, now_s: float, busy_until_s: float | None = None,
    policy: str = "moore_hodgson",
) -> RequestPlan:
    """決定準時集合與順序；deferred 不等於已取消，交由 #15 決定延後或回覆拒絕。

    最佳性只適用已到達、已知固定執行成本、單一序列資源的快照。
    fcfs/edf/spt 對照策略保留所有 ready 請求，包含預測將超時者。
    """
    number(now_s, "now_s")
    if busy_until_s is not None:
        number(busy_until_s, "busy_until_s")
    if policy not in {"moore_hodgson", "fcfs", "edf", "spt"}:
        raise ValueError("未知的 policy")
    requests = list(requests)
    if len({r.request_id for r in requests}) != len(requests):
        raise ValueError("request_id 不可重複")
    start = max(now_s, busy_until_s if busy_until_s is not None else now_s)
    ready = [r for r in requests if r.arrival_s <= now_s]
    future = tuple(r for r in requests if r.arrival_s > now_s)
    key = {
        "moore_hodgson": lambda r: (r.deadline_s, r.request_id),
        "edf": lambda r: (r.deadline_s, r.request_id),
        "fcfs": lambda r: (r.arrival_s, r.request_id),
        "spt": lambda r: (r.prefill_s, r.request_id),
    }[policy]
    ordered = sorted(ready, key=key)
    selected = set()
    heap = []
    elapsed = 0.0
    for i, request in enumerate(ordered):
        selected.add(i)
        elapsed += request.prefill_s
        if policy == "moore_hodgson":
            # 負值讓 min-heap 移除最長工作；成本相同時移除較晚加入者。
            heapq.heappush(heap, (-request.prefill_s, -i, i))
            if start + elapsed > request.deadline_s:
                negative_cost, _, removed = heapq.heappop(heap)
                selected.remove(removed)
                elapsed += negative_cost
    accepted = tuple(r for i, r in enumerate(ordered) if i in selected)
    deferred = tuple(r for i, r in enumerate(ordered) if i not in selected)
    finish = {}
    clock = start
    for request in accepted:
        clock += request.prefill_s
        finish[request.request_id] = clock
    return RequestPlan(accepted, deferred, future, finish)
