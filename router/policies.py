"""router 的排程做法，只做決策、不碰網路，方便在筆電上測。

每種做法都會在請求送到休眠中的模型時喚醒它（論文的 reactivation，作者程式的 activation）。
差別在「先送哪些請求」和「什麼時候讓模型休眠」：

naive   不排程：請求先到先送，不主動讓模型休眠（超賣實驗的「單純隨用隨借」，#100）。
heat    naive 加上照熱度讓位（#150）：超賣時睡著的模型最近 30 秒的 token 流量比同卡醒著的高出門檻以上，
        醒著的那個手上有請求也要讓位，見 HeatPolicy。
paper  照論文 §6.1–6.2，用 scheduler/：
        每張卡用 Moore–Hodgson 挑出能在 TTFT 期限內完成的請求先送；已經超過期限的請求照樣送出（算未達標，不丟）。
        每隔 placement_period_s 用最近的 token 流量跑一次 Algorithm 1，放不下的模型休眠。
author  照作者公開程式（docs/論文與程式差異.md 的 L01、L04、G04）：
        依 arrival + SLO - 預估 prefill 排序，預估 prefill = clamp(prompt × 0.5 / 1024, 0.2, 2.0) 秒；
        某個模型還沒回第一個字的請求超過 10 個就先不送它的；
        模型距上次收到請求超過 50 秒、手上也沒有請求，就讓它休眠，不看記憶體夠不夠。

沒給 MemoryBudget 時（#16 的主實驗、sim/），請求一到就立刻喚醒，不看記憶體。
給了 MemoryBudget 時（#100 的超賣實驗），三種做法共用同一套喚醒規則：同卡醒著的模型加上它放得下才喚醒；
放不下就讓同卡手上沒有請求、最久沒收到請求的模型休眠（讓位），讓了還不夠就等，下一輪再試。
router 喚醒前看實際記憶體（#173）時，若卡上真的放不下，會呼叫 defer_wake 把喚醒退回：模型改回睡著、重新排進等待隊伍，
retry_s 秒內不再試，免得每 20 毫秒就重試一次。
MemoryBudget 再給 max_awake_s 時（#112），連續醒著超過這麼久的模型也可以被換下：同卡最早在等的模型要它讓位才放得下，
就先不送它的新請求（暫停），等它手上送出的請求做完再休眠；沒送的請求留著，它排到等待隊伍最後面。

搬卡（#114）：ModelSpec 有 backup_gpu 的模型，在那張卡上另有一份睡著的備份。paper 每次跑 Algorithm 1 時，
每個模型只能放在目前的卡或備份的卡；建議搬到備份的卡、手上也沒有送出的請求，就搬：原卡醒著的先休眠（變成下次搬回來的備份），
改記到新卡，沒送的請求跟著過去，有請求就在新卡喚醒（照樣看記憶體）。router 負責把網址換成備份的網址。
"""

import heapq
from collections import deque
from dataclasses import dataclass, field, replace

from scheduler import GPU, Model, Request, place_models
from scheduler.runtime import GpuQueue, power_plan

GiB = 1024 ** 3


@dataclass(frozen=True)
class ModelSpec:
    """一個模型在排程上需要的固定資料。prefill 速度與權重大小是估計值，見 README。"""

    name: str
    gpu: int
    weight_bytes: int
    kv_bytes_per_token: int
    prefill_tokens_per_s: float
    backup_gpu: int | None = None  # 睡著的備份在哪張卡（#114）；None 表示沒有備份、不能搬


@dataclass(frozen=True)
class MemoryBudget:
    """超賣時判斷喚醒放不放得下。一個醒著的模型算「權重 + overhead_bytes」，同卡加總不能超過 usable_bytes。
    KV cache 和 PyTorch 暫存的空間要預留在 usable_bytes 以外。"""

    usable_bytes: int
    overhead_bytes: int
    max_awake_s: float | None = None  # 連續醒著最多幾秒，超過且同卡有模型在等就換人（#112）；None 表示只讓閒置的模型讓位


@dataclass
class Pending:
    request_id: str
    model: str
    arrival_s: float
    prompt_tokens: int
    max_tokens: int


@dataclass
class Decision:
    """一輪決策的結果。dispatch 依序送出；sleep、wake 是要叫引擎做的事。
    migrate 的 (模型, 原卡, 新卡) 要在 sleep 之後、wake 之前換網址：sleep 叫的是原卡那份，wake 叫的是新卡那份。"""

    dispatch: list[str] = field(default_factory=list)
    sleep: list[str] = field(default_factory=list)
    migrate: list[tuple[str, int, int]] = field(default_factory=list)
    wake: list[str] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)


class Policy:
    """共同部分：追蹤每個模型醒著與否、等待中與送出後還沒回第一個字的請求。"""

    def __init__(self, specs: list[ModelSpec], ttft_slo_s: float, memory: MemoryBudget | None = None):
        self.specs = {s.name: s for s in specs}
        self.ttft_slo_s = ttft_slo_s
        self.memory = memory
        self.want_wake: dict[str, float] = {}  # 有 MemoryBudget 時：等著喚醒的模型 → 第一次要喚醒的時間
        self.awake = {s.name: True for s in specs}
        self.waiting_first_token: dict[str, int] = {s.name: 0 for s in specs}
        self.active: dict[str, int] = {s.name: 0 for s in specs}  # 送出後還沒結束的請求
        # 還沒收到請求的模型從 router 啟動（時間 0）開始算閒置，不然一啟動就會被當成閒置太久
        self.last_arrival: dict[str, float] = {s.name: 0.0 for s in specs}
        self.awake_since: dict[str, float] = {s.name: 0.0 for s in specs}  # 這次醒來的時間，算連續醒著多久
        self.held: set[str] = set()  # 時間到、等著換下的模型：這一輪不送它的請求
        self.retry_at: dict[str, float] = {}  # 喚醒被退回的模型（#173）：這個時間之前不再試
        self.pending: dict[str, Pending] = {}

    def arrive(self, item: Pending) -> list[str]:
        """回傳要立刻喚醒的模型。有 MemoryBudget 時一律回傳空的，喚醒改由 decide() 看記憶體決定。"""
        if item.model not in self.specs:
            raise KeyError(f"沒有這個模型：{item.model}")
        self.pending[item.request_id] = item
        self.last_arrival[item.model] = item.arrival_s
        self._enqueue(item)
        if not self.awake[item.model]:
            if self.memory is not None:
                self.want_wake.setdefault(item.model, item.arrival_s)
                return []
            self.awake[item.model] = True
            return [item.model]
        return []

    def cancel(self, request_id: str) -> bool:
        """拒絕還沒送出的請求（等太久，#114）。已經送出就回傳 False，照常處理。"""
        item = self.pending.pop(request_id, None)
        if item is None:
            return False
        self._dequeue(item)
        if item.model in self.want_wake and not self._busy(item.model):
            del self.want_wake[item.model]  # 沒有請求要它了，不用喚醒
        return True

    def first_token(self, model: str) -> None:
        self.waiting_first_token[model] -= 1

    def finished(self, model: str, got_first_token: bool) -> None:
        if not got_first_token:
            self.waiting_first_token[model] -= 1
        self.active[model] -= 1
        if model in self.want_wake and not self._busy(model):
            del self.want_wake[model]  # 送出後還沒醒就被拒絕（#114）：沒有請求要它了，不用喚醒

    def defer_wake(self, model: str, now_s: float, retry_s: float) -> None:
        """喚醒前發現卡上實際放不下（#173）：當作沒叫醒，retry_s 秒後再照規則試。
        已經送出、在等它醒來的請求留著，所以它仍算「手上有請求」，會再排進等待隊伍。"""
        self.awake[model] = False
        self.retry_at[model] = now_s + retry_s
        if self._busy(model):
            self.want_wake.setdefault(model, now_s)

    def _can_try(self, model: str, now_s: float) -> bool:
        return self.retry_at.get(model, 0.0) <= now_s

    def _sent(self, request_id: str) -> Pending:
        item = self.pending.pop(request_id)
        self.waiting_first_token[item.model] += 1
        self.active[item.model] += 1
        return item

    def _busy(self, model: str) -> bool:
        return self.active[model] > 0 or any(p.model == model for p in self.pending.values())

    def _enqueue(self, item: Pending) -> None:
        raise NotImplementedError

    def _dequeue(self, item: Pending) -> None:
        raise NotImplementedError

    def _decide(self, now_s: float) -> Decision:
        raise NotImplementedError

    def decide(self, now_s: float) -> Decision:
        self.held = self._expired_to_hold(now_s)
        d = self._decide(now_s)
        if self.memory is not None:
            self._wake_with_room(d, now_s)
        return d

    def _footprint(self, name: str) -> int:
        return self.specs[name].weight_bytes + self.memory.overhead_bytes

    def _make_room(self, name: str, extra: set[str], keep: set[str] = frozenset()) -> list[str] | None:
        """要喚醒 name 得讓哪些同卡模型休眠；讓了還放不下就回傳 None。
        先讓閒置最久的，不夠再讓 extra 裡手上還有請求的模型，照 _preempt_order 先後讓。keep 裡的模型不讓。"""
        gpu = self.specs[name].gpu
        on_gpu = [o for o in self.specs if self.specs[o].gpu == gpu and self.awake[o]]
        free = self.memory.usable_bytes - sum(self._footprint(o) for o in on_gpu)
        need = self._footprint(name)
        movable = [o for o in on_gpu if o not in keep]
        idle = sorted((o for o in movable if not self._busy(o)), key=lambda o: (self.last_arrival[o], o))
        busy = sorted((o for o in movable if o in extra and self._busy(o)), key=self._preempt_order)
        evict = []
        for o in idle + busy:
            if free >= need:
                break
            evict.append(o)
            free += self._footprint(o)
        return evict if free >= need else None

    def _wake_order(self, now_s: float) -> list[str]:
        """等著喚醒的模型照什麼順序處理：先等先喚醒。"""
        return sorted(self.want_wake, key=lambda n: (self.want_wake[n], n))

    def _preemptible(self, name: str, now_s: float) -> set[str]:
        """為了喚醒 name，哪些醒著的模型手上還有請求也可以換下：連續醒著超過 max_awake_s 的（#112）。"""
        if self.memory.max_awake_s is None:
            return set()
        return {o for o in self.specs if self.awake[o] and now_s - self.awake_since[o] >= self.memory.max_awake_s}

    def _preempt_order(self, name: str):
        """手上有請求的模型要換下時誰先：醒最久的先。"""
        return self.awake_since[name], name

    def _preempt_note(self, name: str, preempted: list[str], now_s: float) -> dict:
        return {"expired": preempted}

    def _expired_to_hold(self, now_s: float) -> set[str]:
        """每張卡排第一個在等的模型，若要 _preemptible 的模型讓位才放得下，就暫停送那些模型的請求。
        只看排第一的那一個，後面的照順序等，不插隊。"""
        if self.memory is None:
            return set()
        held, seen = set(), set()
        for name in self._wake_order(now_s):
            gpu = self.specs[name].gpu
            if gpu in seen or not self._can_try(name, now_s):
                continue
            seen.add(gpu)
            evict = self._make_room(name, self._preemptible(name, now_s)) or []
            held.update(o for o in evict if self._busy(o))
        return held

    def _wake_with_room(self, d: Decision, now_s: float) -> None:
        """照 _wake_order 喚醒。放不下就讓同卡閒置最久的模型休眠；讓了還不夠就這輪不動，等有模型閒下來。
        暫停中的模型手上送出的請求都做完了，也可以讓位。"""
        for name in self._wake_order(now_s):
            if not self._can_try(name, now_s):
                continue
            drained = {o for o in self.held if self.active[o] == 0}
            # 這輪剛決定喚醒的不讓：router 先休眠再喚醒，同一個模型兩邊都有會變成醒著卻沒算進預算
            evict = self._make_room(name, drained, keep=set(d.wake))
            if evict is None:
                continue
            preempted = []
            for o in evict:
                self.awake[o] = False
                d.sleep.append(o)
                if self._busy(o):  # 暫停後換下、還有沒送的請求：排到隊伍最後，等下次輪到再醒
                    self.want_wake.setdefault(o, now_s)
                    preempted.append(o)
            self.awake[name] = True
            self.awake_since[name] = now_s
            del self.want_wake[name]
            d.wake.append(name)
            if evict:
                note = {"event": "make_room", "wake": name, "evict": evict}
                if preempted:
                    note.update(self._preempt_note(name, preempted, now_s))
                d.notes.append(note)


class NaivePolicy(Policy):
    """不排程：每輪把等待中的請求照到達順序全部送出，不主動讓模型休眠。"""

    def __init__(self, specs: list[ModelSpec], ttft_slo_s: float, memory: MemoryBudget | None = None):
        super().__init__(specs, ttft_slo_s, memory)
        self.queue: deque[str] = deque()

    def _enqueue(self, item: Pending) -> None:
        self.queue.append(item.request_id)

    def _dequeue(self, item: Pending) -> None:
        self.queue.remove(item.request_id)

    def _decide(self, now_s: float) -> Decision:
        d = Decision()
        held: deque[str] = deque()
        while self.queue:
            request_id = self.queue.popleft()
            if self.pending[request_id].model in self.held:
                held.append(request_id)
                continue
            self._sent(request_id)
            d.dispatch.append(request_id)
        self.queue = held
        return d


class HeatPolicy(NaivePolicy):
    """照熱度決定誰醒著（#150）：送出、讓閒置模型讓位都跟 naive 一樣，另外：
    熱度是每個模型最近 rate_window_s 秒到達的 token 數（prompt + 輸出上限）除以秒數，跟 paper 跑 Algorithm 1 用的相同，
    只算已經到達的請求。睡著的模型熱度超過同卡某個醒著模型的 (1 + threshold) 倍，醒著的那個手上有請求也可以換下：
    先暫停、手上送出的請求做完再休眠，跟 #112 的時間上限走同一套流程。等著喚醒的模型照熱度高的先，換下時冷的先。"""

    def __init__(self, specs: list[ModelSpec], ttft_slo_s: float, memory: MemoryBudget, *, threshold: float,
                 rate_window_s: float = 30):
        super().__init__(specs, ttft_slo_s, memory)
        self.threshold = threshold
        self.rate_window_s = rate_window_s
        self.token_log: deque[tuple[float, str, int]] = deque()  # (時間, 模型, prompt + 輸出上限)
        self.heat: dict[str, float] = {s.name: 0.0 for s in specs}

    def _enqueue(self, item: Pending) -> None:
        super()._enqueue(item)
        self.token_log.append((item.arrival_s, item.model, item.prompt_tokens + item.max_tokens))

    def heat_at(self, now_s: float) -> dict[str, float]:
        """now_s 往前 rate_window_s 秒內到達的 token 數 ÷ 秒數。比 now_s 晚到的不算。"""
        while self.token_log and self.token_log[0][0] <= now_s - self.rate_window_s:
            self.token_log.popleft()
        tokens = {name: 0 for name in self.specs}
        for t, model, n in self.token_log:
            if t <= now_s:
                tokens[model] += n
        return {name: n / self.rate_window_s for name, n in tokens.items()}

    def decide(self, now_s: float) -> Decision:
        self.heat = self.heat_at(now_s)
        return super().decide(now_s)

    def _wake_order(self, now_s: float) -> list[str]:
        return sorted(self.want_wake, key=lambda n: (-self.heat[n], self.want_wake[n], n))

    def _preemptible(self, name: str, now_s: float) -> set[str]:
        return {o for o in self.specs
                if self.awake[o] and self.heat[name] > self.heat[o] * (1 + self.threshold)}

    def _preempt_order(self, name: str):
        return self.heat[name], self.awake_since[name], name

    def _preempt_note(self, name: str, preempted: list[str], now_s: float) -> dict:
        return {"preempted": preempted, "heat": {o: round(self.heat[o], 1) for o in (name, *preempted)}}


class PaperPolicy(Policy):
    def __init__(self, specs: list[ModelSpec], ttft_slo_s: float, *, gpu_capacity_bytes: int,
                 gpu_reserve_bytes: int, tpot_slo_s: float, placement_period_s: float = 10,
                 rate_window_s: float = 30, memory: MemoryBudget | None = None,
                 migration_threshold: float = 0):
        super().__init__(specs, ttft_slo_s, memory)
        gpus = {s.gpu for s in specs} | {s.backup_gpu for s in specs if s.backup_gpu is not None}
        self.queues = {g: GpuQueue() for g in sorted(gpus)}
        self.migration_threshold = migration_threshold
        self.can_migrate = any(s.backup_gpu is not None for s in specs)
        self.gpu_capacity_bytes = gpu_capacity_bytes
        self.gpu_reserve_bytes = gpu_reserve_bytes
        self.tpot_slo_s = tpot_slo_s
        self.placement_period_s = placement_period_s
        self.rate_window_s = rate_window_s
        self.next_placement_s: float | None = None
        self.token_log: deque[tuple[float, str, int]] = deque()  # (時間, 模型, prompt + 輸出上限)

    def _enqueue(self, item: Pending) -> None:
        spec = self.specs[item.model]
        self.queues[spec.gpu].add(Request(item.request_id, item.model, item.arrival_s, item.prompt_tokens,
                                          spec.prefill_tokens_per_s, self.ttft_slo_s))
        self.token_log.append((item.arrival_s, item.model, item.prompt_tokens + item.max_tokens))

    def _dequeue(self, item: Pending) -> None:
        queue = self.queues[self.specs[item.model].gpu]
        queue.pending = [r for r in queue.pending if r.request_id != item.request_id]

    def _decide(self, now_s: float) -> Decision:
        d = Decision()
        for gpu, queue in self.queues.items():
            # 暫停中的模型（#112）這輪不排它的請求，排完再放回佇列
            held = [r for r in queue.pending if r.model_id in self.held]
            queue.pending = [r for r in queue.pending if r.model_id not in self.held]
            # 已經超過期限的請求不論怎麼排都來不及，直接送出，記為逾期
            late = [r for r in queue.pending if r.deadline_s < now_s]
            queue.pending = [r for r in queue.pending if r.deadline_s >= now_s]
            plan = queue.dispatch(now_s)
            for r in (*plan.accepted, *late):
                self._sent(r.request_id)
                d.dispatch.append(r.request_id)
            if late:
                d.notes.append({"event": "late", "gpu": gpu, "requests": [r.request_id for r in late]})
            queue.events.clear()
            queue.pending += held
        if self.next_placement_s is None:
            self.next_placement_s = now_s + self.placement_period_s
        elif now_s >= self.next_placement_s:
            self.next_placement_s = now_s + self.placement_period_s
            self._place(now_s, d)
        return d

    def _place(self, now_s: float, d: Decision) -> None:
        while self.token_log and self.token_log[0][0] < now_s - self.rate_window_s:
            self.token_log.popleft()
        tokens = {name: 0 for name in self.specs}
        for _, model, n in self.token_log:
            tokens[model] += n
        # 有備份時每個模型只能放在目前的卡或備份的卡（#114）；完全沒有備份時照原本的 Algorithm 1，不限卡
        models = [Model(s.name, s.weight_bytes, tokens[s.name] / self.rate_window_s, s.kv_bytes_per_token,
                        self.tpot_slo_s, s.gpu, allowed_gpus=self._allowed_gpus(s)) for s in self.specs.values()]
        gpus = [GPU(g, self.gpu_capacity_bytes, self.gpu_reserve_bytes) for g in self.queues]
        plan = place_models(models, gpus, migration_threshold=self.migration_threshold)
        power = power_plan(models, plan)
        # 只讓手上沒有請求的模型休眠
        for name in power.sleep:
            if self.awake[name] and not self._busy(name):
                self.awake[name] = False
                d.sleep.append(name)
        d.notes.append({"event": "placement", "sleep": list(power.sleep),
                        "pending_migration": [list(m) for m in power.pending_migration]})
        # 沒有備份時建議的卡不會是備份的卡，不搬，模型留在原卡
        for name, _, dst in power.pending_migration:
            if self.specs[name].backup_gpu == dst:
                self._migrate(name, now_s, d)

    def _allowed_gpus(self, spec: ModelSpec) -> tuple[int, ...] | None:
        if not self.can_migrate:
            return None
        return (spec.gpu,) if spec.backup_gpu is None else (spec.gpu, spec.backup_gpu)

    def _migrate(self, name: str, now_s: float, d: Decision) -> None:
        """搬到備份的卡。手上有送出、還沒做完的請求就不搬，下一輪 Algorithm 1 還會再建議。"""
        if self.active[name] > 0:
            d.notes.append({"event": "migrate_skipped", "model": name, "reason": "busy"})
            return
        spec = self.specs[name]
        src, dst = spec.gpu, spec.backup_gpu
        if self.awake[name]:
            self.awake[name] = False
            d.sleep.append(name)
        self.specs[name] = replace(spec, gpu=dst, backup_gpu=src)
        moved = [r for r in self.queues[src].pending if r.model_id == name]
        self.queues[src].pending = [r for r in self.queues[src].pending if r.model_id != name]
        self.queues[dst].pending += moved
        d.migrate.append((name, src, dst))
        d.notes.append({"event": "migrate", "model": name, "from": src, "to": dst, "requests": len(moved)})
        if moved and name not in self.want_wake:
            if self.memory is not None:
                self.want_wake[name] = now_s
            else:
                self.awake[name] = True
                self.awake_since[name] = now_s
                d.wake.append(name)


class AuthorPolicy(Policy):
    BACKEND_QUEUE_LIMIT = 10
    IDLE_EVICTION_S = 50

    def __init__(self, specs: list[ModelSpec], ttft_slo_s: float, memory: MemoryBudget | None = None):
        super().__init__(specs, ttft_slo_s, memory)
        self.heap: list[tuple[float, int, str]] = []
        self.seq = 0

    def _enqueue(self, item: Pending) -> None:
        estimated_prefill = min(max(item.prompt_tokens * 0.5 / 1024, 0.2), 2.0)
        priority = item.arrival_s + self.ttft_slo_s - estimated_prefill
        heapq.heappush(self.heap, (priority, self.seq, item.request_id))
        self.seq += 1

    def _dequeue(self, item: Pending) -> None:
        self.heap = [entry for entry in self.heap if entry[2] != item.request_id]
        heapq.heapify(self.heap)

    def _decide(self, now_s: float) -> Decision:
        d = Decision()
        # 門檻用這一輪開始時的快照，本輪放行的不更新（作者程式 L04 的行為）
        snapshot = dict(self.waiting_first_token)
        skipped = []
        while self.heap:
            entry = heapq.heappop(self.heap)
            model = self.pending[entry[2]].model
            if model in self.held or snapshot[model] > self.BACKEND_QUEUE_LIMIT:
                skipped.append(entry)
                continue
            self._sent(entry[2])
            d.dispatch.append(entry[2])
        for entry in skipped:
            heapq.heappush(self.heap, entry)
        for name in self.specs:
            if (self.awake[name] and now_s - self.last_arrival[name] > self.IDLE_EVICTION_S
                    and not self._busy(name)):
                self.awake[name] = False
                d.sleep.append(name)
        return d


def make_policy(name: str, specs: list[ModelSpec], ttft_slo_s: float, memory: MemoryBudget | None = None, *,
                migration_threshold: float = 0, heat_threshold: float | None = None) -> Policy:
    if name != "paper" and any(s.backup_gpu is not None for s in specs):
        raise ValueError(f"只有 paper 會搬卡，{name} 不要給備份")
    if (name == "heat") != (heat_threshold is not None):
        raise ValueError("--heat-threshold 只給 heat 用，而且 heat 一定要給")
    if name == "naive":
        return NaivePolicy(specs, ttft_slo_s, memory)
    if name == "heat":
        # 沒有記憶體預算時請求一到就喚醒，不會有人讓位；跟時間上限一起用會分不出是誰的效果
        if memory is None or memory.max_awake_s is not None:
            raise ValueError("heat 要給 --usable-gib，不能跟 --max-awake-s 一起用")
        return HeatPolicy(specs, ttft_slo_s, memory, threshold=heat_threshold)
    if name == "author":
        return AuthorPolicy(specs, ttft_slo_s, memory)
    if name == "paper":
        # 每張 RTX 5090 32 GiB，留 4 GiB 給 CUDA context、CUDA graph 與工作暫存；TPOT 目標見 README
        return PaperPolicy(specs, ttft_slo_s, gpu_capacity_bytes=32 * GiB, gpu_reserve_bytes=4 * GiB,
                           tpot_slo_s=0.1, memory=memory, migration_threshold=migration_threshold)
    raise ValueError(f"不認得的排程做法：{name}（可用 naive、heat、paper、author）")
