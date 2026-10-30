"""把排程決策接到引擎的休眠與喚醒。這裡不啟動 GPU，也不搬移權重。

vLLM 要在啟動時加上 --enable-sleep-mode。休眠是 POST /sleep?level=1
（權重先卸到 CPU），喚醒是 POST /wake_up。
"""

from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import Request as HttpRequest, urlopen

from .placement import Model, PlacementPlan
from .requests import Request, RequestPlan, schedule_requests


@dataclass(frozen=True)
class PowerPlan:
    """wake：已在目標卡上，應該醒著。sleep：這輪不服務。
    hold：同一組分片有人放不下，整組都不准醒。
    pending_migration：建議搬到另一張卡，但權重還沒搬，所以不假裝已經搬完。
    """

    wake: tuple[str, ...]
    sleep: tuple[str, ...]
    hold: tuple[str, ...]
    pending_migration: tuple[tuple[str, int, int], ...]


def power_plan(models: list[Model], plan: PlacementPlan) -> PowerPlan:
    """依放置結果決定誰該醒、誰該睡。不會呼叫引擎。"""
    by_id = {m.model_id: m for m in models}
    unknown = [name for name in (*plan.assignments, *plan.unplaced) if name not in by_id]
    if unknown:
        raise ValueError(f"放置結果有未知模型：{unknown}")
    held_groups = {m.shard_group for m in models if m.shard_group and m.model_id in plan.unplaced}
    wake, sleep, hold, pending = [], [], [], []
    for model in sorted(models, key=lambda m: m.model_id):
        if model.shard_group in held_groups:
            hold.append(model.model_id)
            sleep.append(model.model_id)
            continue
        target = plan.assignments.get(model.model_id)
        if target is None:
            sleep.append(model.model_id)
            continue
        if model.current_gpu is None or model.current_gpu == target:
            wake.append(model.model_id)
        else:
            pending.append((model.model_id, model.current_gpu, target))
    return PowerPlan(tuple(wake), tuple(sleep), tuple(hold), tuple(pending))


class GpuQueue:
    """一張卡上已到達、還沒送進引擎的請求。accepted 會移出佇列，deferred 留下並記一筆。"""

    def __init__(self) -> None:
        self.pending: list[Request] = []
        self.busy_until_s: float | None = None
        self.events: list[dict] = []

    def add(self, request: Request) -> None:
        if any(item.request_id == request.request_id for item in self.pending):
            raise ValueError(f"request_id 重複：{request.request_id}")
        self.pending.append(request)

    def dispatch(self, now_s: float, *, policy: str = "moore_hodgson") -> RequestPlan:
        plan = schedule_requests(self.pending, now_s=now_s, busy_until_s=self.busy_until_s, policy=policy)
        accepted = {item.request_id for item in plan.accepted}
        self.pending = [item for item in self.pending if item.request_id not in accepted]
        if plan.predicted_finish_s:
            self.busy_until_s = max(plan.predicted_finish_s.values())
        for item in plan.deferred:
            self.events.append({
                "request_id": item.request_id,
                "action": "deferred",
                "now_s": now_s,
                "reason": "本輪未選中，留在佇列等下一輪",
            })
        return plan


class Engine:
    def sleep(self) -> None:
        raise NotImplementedError

    def wake(self) -> None:
        raise NotImplementedError


class RecordingEngine(Engine):
    """筆電測試用，只記下被叫了幾次。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def sleep(self) -> None:
        self.calls.append("sleep")

    def wake(self) -> None:
        self.calls.append("wake")


def apply_power(engines: dict[str, Engine], plan: PowerPlan) -> None:
    """先睡再醒。pending_migration 不會在這裡執行。"""
    missing = [name for name in (*plan.sleep, *plan.wake) if name not in engines]
    if missing:
        raise KeyError(f"沒有這些模型的引擎：{missing}")
    for name in plan.sleep:
        engines[name].sleep()
    for name in plan.wake:
        engines[name].wake()


class VllmEngine(Engine):
    """對一台已經開好的 vLLM 呼叫休眠與喚醒。base_url 是它的根網址，不含 /v1。"""

    def __init__(self, base_url: str, *, level: int = 1, timeout_s: float = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.level = level
        self.timeout_s = timeout_s

    def sleep(self) -> None:
        _post(f"{self.base_url}/sleep?level={self.level}", self.timeout_s)

    def wake(self) -> None:
        _post(f"{self.base_url}/wake_up", self.timeout_s)


def _post(url: str, timeout_s: float) -> None:
    request = HttpRequest(url, data=b"", method="POST")
    try:
        with urlopen(request, timeout=timeout_s) as response:
            if response.status >= 300:
                raise RuntimeError(f"{url} 回了 {response.status}")
    except URLError as exc:
        raise RuntimeError(f"連不到 {url}：{exc}") from exc
