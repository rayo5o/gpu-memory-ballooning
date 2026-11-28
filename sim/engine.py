"""離散事件模擬：多張卡、多個模型、七種做法（fixed、kvcached、paper、author、paper-migrate、naive、heat）。

不碰 GPU。每張卡只模擬兩件事：
  記憶體  每個請求佔 (prompt + 已輸出) 個 token 的 KV cache，以 16 個 token 為一塊配置；放不下就排隊，
          正在跑的請求要長大卻沒空間時，搶占最後加入的那個（跟 vLLM 一樣丟掉 KV、之後重算）
  運算    同一張卡上有工作的模型輪流跑一步；一步的時間 = 固定開銷 + 每個 decode 請求的成本 + prefill token 數 / prefill 速度
paper、author 直接用 router/policies.py 的決策程式，模擬器只負責讓時間前進、回報第一個字和請求結束。
paper-migrate 是本模擬器的延伸：同樣用 PaperPolicy，但真的執行 Algorithm 1 建議的搬卡（router 還沒做），
只搬手上沒有請求的模型：在原卡休眠、改記到新卡，下次有請求就在新卡喚醒。
喚醒時空間不夠，先讓同卡閒置最久的模型休眠（讓位）。

超賣（#169，SimConfig 給 usable_bytes）：跟超賣實驗的 router 一樣把 MemoryBudget 交給 policy，誰喚醒、誰讓位都由
router/policies.py 決定（naive、heat、paper、author 都可以），模擬器照 router/server.py 執行：
  休眠、喚醒  同一張卡一次只做一個，照決定的順序排隊；各要 SLEEP_S、WAKE_S 秒。決定休眠或喚醒的當下，送到這個模型的請求就先等著
  搬卡        ModelCfg 給 backup_gpu 時 paper 會搬（#114）：原卡那份的權重留在原卡，等它的休眠做完才釋放，新卡那份再照規則喚醒
  拒絕        給 reject_after_s 時，請求從到達算起這麼久還沒回第一個字就放棄（router 回 503），算未達標
router 喚醒前不看實際記憶體，模擬器也不看：醒來後卡上放不下的部分，由醒著模型的 KV cache 讓出來（搶占），次數記在 overcommits。
"""

import heapq
from collections import deque
from dataclasses import dataclass, field, replace
from math import ceil

from router.__main__ import MODEL_TABLE
from router.policies import MemoryBudget, ModelSpec, Pending, make_policy
from scheduler.runtime import GpuQueue

GiB = 1024 ** 3
BLOCK_TOKENS = 16  # vLLM 預設的 KV 區塊大小
MAX_BATCHED_TOKENS = 8192  # 一步最多 prefill 的 token 數
MAX_RUNNING = 256  # 一個模型同時跑的請求上限
POLICY_PERIOD_S = 0.02  # router 沒有新請求時每 20 毫秒決策一次，跟 router/README.md 相同
DRAIN_S = 300  # 流量結束後最多再模擬多久

# 每步固定開銷（秒）與喚醒時間（秒）。
# 開銷由 #16 低負載（2 倍速）的 TPOT 中位數校準：0.5B 3.2 毫秒、1.5B 4.3 毫秒，再依權重大小線性外推到 3B、7B。
# 喚醒時間是 #60 wake-latency 的實測平均。
STEP_OVERHEAD_S = {name: (2.68 + 0.561 * weight / GiB) / 1000 for name, (weight, _, _) in MODEL_TABLE.items()}
DECODE_COST_S = 0.00005  # 每個 decode 請求多花的時間，讓批次變大時一步稍微變慢
# HTTP、tokenize 等 GPU 以外的時間，直接加在 TTFT 上。由 #16 低負載的 TTFT 中位數（0.021 秒）減去模擬值（0.011 秒）估得
REQUEST_OVERHEAD_S = 0.01
WAKE_S = {
    "Qwen/Qwen2.5-0.5B-Instruct": 0.16,
    "Qwen/Qwen2.5-1.5B-Instruct": 0.23,
    "Qwen/Qwen2.5-3B-Instruct": 0.35,
    "Qwen/Qwen2.5-7B-Instruct": 0.66,
}
# 休眠時間（秒），只有超賣（usable_bytes）時用，其他情況休眠不花時間。3B、7B 是 #110 router 記錄的中位數
# （events.jsonl 的 sleep，0.26、0.59 秒），0.5B、1.5B 依權重大小線性外推
SLEEP_S = {
    "Qwen/Qwen2.5-0.5B-Instruct": 0.07,
    "Qwen/Qwen2.5-1.5B-Instruct": 0.14,
    "Qwen/Qwen2.5-3B-Instruct": 0.26,
    "Qwen/Qwen2.5-7B-Instruct": 0.59,
}
MODES = ("fixed", "kvcached", "paper", "author", "paper-migrate", "naive", "heat")
BUDGET_MODES = ("fixed", "naive", "heat", "paper", "author")  # 超賣時可用的做法；fixed 不經過 policy，只用到拒絕


@dataclass(frozen=True)
class ModelCfg:
    """一個模型放在哪張卡。resident=False 代表一開始放不進記憶體：fixed、kvcached 無法服務它，paper、author 讓它先休眠。
    fixed_kv_tokens 只在 fixed 用：這個模型固定分到的 KV token 數。backup_gpu：另一張卡上有睡著的備份（#114），只有超賣的 paper 會搬。"""

    name: str
    hf_name: str
    gpu: int
    resident: bool = True
    fixed_kv_tokens: int = 0
    backup_gpu: int | None = None


@dataclass(frozen=True)
class SimConfig:
    mode: str
    gpu_capacity_bytes: float = 32 * GiB
    model_overhead_bytes: float = 1 * GiB  # 每個醒著的模型在權重與 KV 之外的開銷（CUDA graph、暫存），由 #16 的 vLLM 啟動紀錄估得
    ttft_slo_s: float = 2.0
    # Algorithm 1 的搬移門檻：新卡的 KVPR 要比原卡低超過這個值才搬，跟 router 的 --migration-threshold 相同。
    # 只有 paper、paper-migrate 用得到；真機 #146 用 0.003 與 0.1
    migration_threshold: float = 0
    # 超賣（#169）：給了就是 router 的 --usable-gib，每張卡給醒著的模型（權重 + budget_overhead_bytes）用多少
    usable_bytes: float | None = None
    budget_overhead_bytes: float = 0.5 * GiB  # router 的 --overhead-gib
    heat_threshold: float | None = None  # heat 的 --heat-threshold
    reject_after_s: float | None = None  # router 的 --reject-after-s
    # 每一步的時間乘上這個數，看結果對運算速度多敏感（#169：模擬的每字時間跟真機差約 10%，低負載偏慢、高負載偏快）
    step_time_scale: float = 1.0


@dataclass
class TraceReq:
    request_id: str
    model: str
    arrival_s: float
    prompt_tokens: int
    max_tokens: int


@dataclass
class Outcome:
    request_id: str
    model: str
    arrival_s: float
    ttft_s: float | None = None  # 從到達算起；None 代表沒有回第一個字（失敗）
    finish_s: float | None = None
    preempted: int = 0


@dataclass
class _Req:
    trace: TraceReq
    out: Outcome
    generated: int = 0
    blocks: int = 0
    prefilled: bool = False

    def need_blocks(self) -> int:
        return ceil((self.trace.prompt_tokens + self.generated + 1) / BLOCK_TOKENS)


@dataclass
class _Model:
    cfg: ModelCfg
    weight_bytes: float
    kv_bytes_per_token: int
    prefill_tokens_per_s: float
    awake: bool
    ready: bool  # 醒著且喚醒已完成
    waiting: deque = field(default_factory=deque)
    running: list = field(default_factory=list)
    used_blocks: int = 0

    @property
    def block_bytes(self) -> int:
        return BLOCK_TOKENS * self.kv_bytes_per_token


@dataclass
class _Gpu:
    gpu_id: int
    models: list
    busy: bool = False
    rr: int = 0  # 輪流的起點
    wake_queue: deque = field(default_factory=deque)
    # 超賣：等著做的休眠、喚醒（_PowerOp），正在做的那個，以及搬走的模型留在這張卡、還沒睡完的權重
    power: deque = field(default_factory=deque)
    current: "_PowerOp | None" = None
    ghost_bytes: float = 0.0


@dataclass
class _PowerOp:
    """一次休眠或喚醒。ghost=True：模型已經搬到別張卡，這是原卡那份的動作，只影響原卡的記憶體。"""

    action: str  # "sleep" 或 "wake"
    model: "_Model"
    ghost: bool = False


@dataclass
class SimStats:
    outcomes: list
    sleeps: int = 0
    wakes: int = 0
    preemptions: int = 0
    migrations: int = 0
    rejected: int = 0
    overcommits: int = 0  # 超賣時喚醒後卡上放不下的次數；真機上可能爆記憶體


class Simulation:
    def __init__(self, cfg: SimConfig, models: list[ModelCfg], trace: list[TraceReq]):
        if cfg.mode not in MODES:
            raise ValueError(f"不認得的做法：{cfg.mode}（可用 {', '.join(MODES)}）")
        self.cfg = cfg
        self.models: dict[str, _Model] = {}
        for m in models:
            weight, kv, prefill = MODEL_TABLE[m.hf_name]
            self.models[m.name] = _Model(m, weight, kv, prefill, awake=m.resident, ready=m.resident)
        self.gpus: dict[int, _Gpu] = {}
        for m in self.models.values():
            self.gpus.setdefault(m.cfg.gpu, _Gpu(m.cfg.gpu, [])).models.append(m)
        self.trace = sorted(trace, key=lambda r: (r.arrival_s, r.request_id))
        self.trace_by_id = {r.request_id: r for r in self.trace}
        self.last_arrival = self.trace[-1].arrival_s if self.trace else 0.0
        self.outcomes = {r.request_id: Outcome(r.request_id, r.model, r.arrival_s) for r in self.trace}
        self.stats = SimStats(list(self.outcomes.values()))
        self.events: list = []
        self.seq = 0
        self.now = 0.0
        self.policy = None
        self.budget = cfg.usable_bytes is not None
        if self.budget and cfg.mode not in BUDGET_MODES:
            raise ValueError(f"超賣（usable_bytes）只支援 {', '.join(BUDGET_MODES)}，不支援 {cfg.mode}")
        if not self.budget and cfg.mode in ("naive", "heat"):
            raise ValueError(f"{cfg.mode} 是超賣實驗的做法，要給 usable_bytes")
        if not self.budget and any(m.backup_gpu is not None for m in models):
            raise ValueError("備份（backup_gpu）只在超賣時用；沒有記憶體預算的搬卡請用 paper-migrate")
        for g in {m.backup_gpu for m in models} - {None}:
            self.gpus.setdefault(g, _Gpu(g, []))
        if cfg.mode in ("paper", "author", "paper-migrate", "naive", "heat"):
            specs = [ModelSpec(m.cfg.name, m.cfg.gpu, int(m.weight_bytes), m.kv_bytes_per_token,
                               m.prefill_tokens_per_s, m.cfg.backup_gpu) for m in self.models.values()]
            memory = MemoryBudget(int(cfg.usable_bytes), int(cfg.budget_overhead_bytes)) if self.budget else None
            self.policy = make_policy("paper" if cfg.mode == "paper-migrate" else cfg.mode, specs, cfg.ttft_slo_s,
                                      memory, migration_threshold=cfg.migration_threshold,
                                      heat_threshold=cfg.heat_threshold if cfg.mode == "heat" else None)
            for m in self.models.values():
                self.policy.awake[m.cfg.name] = m.awake
            if cfg.mode == "paper-migrate":
                # Algorithm 1 只看得到 policy.queues 裡的卡；搬卡後模型可能落到原本沒有它的卡
                for g in self.gpus:
                    self.policy.queues.setdefault(g, GpuQueue())

    # ---- 記憶體 ----

    def _free_bytes(self, gpu: _Gpu) -> float:
        """kvcached 類做法：整張卡扣掉醒著模型的權重、開銷與所有 KV 後還剩多少。"""
        used = sum(m.weight_bytes + self.cfg.model_overhead_bytes for m in gpu.models if m.awake)
        used += sum(m.used_blocks * m.block_bytes for m in gpu.models)
        return self.cfg.gpu_capacity_bytes - used - gpu.ghost_bytes

    def _free_blocks(self, m: _Model) -> int:
        if self.cfg.mode == "fixed":
            return m.cfg.fixed_kv_tokens // BLOCK_TOKENS - m.used_blocks
        return int(self._free_bytes(self.gpus[m.cfg.gpu]) // m.block_bytes)

    def _never_fits(self, m: _Model, req: TraceReq) -> bool:
        need = ceil((req.prompt_tokens + req.max_tokens) / BLOCK_TOKENS)
        if self.cfg.mode == "fixed":
            return need > m.cfg.fixed_kv_tokens // BLOCK_TOKENS
        others = sum(o.weight_bytes + self.cfg.model_overhead_bytes
                     for o in self.gpus[m.cfg.gpu].models if o is not m and o.cfg.resident)
        alone = self.cfg.gpu_capacity_bytes - m.weight_bytes - self.cfg.model_overhead_bytes
        # paper、author 可以讓別人休眠，只有自己醒著時都放不下才算永遠放不下；fixed、kvcached 的常駐模型一直醒著
        room = alone if self.policy else alone - others
        return need * m.block_bytes > room

    # ---- 事件 ----

    def _at(self, t: float, fn, *args) -> None:
        heapq.heappush(self.events, (t, self.seq, fn, args))
        self.seq += 1

    def run(self) -> SimStats:
        for r in self.trace:
            self._at(r.arrival_s, self._arrive, r)
        if self.policy:
            self._at(0.0, self._tick)
        while self.events:
            self.now, _, fn, args = heapq.heappop(self.events)
            fn(*args)
        return self.stats

    def _arrive(self, r: TraceReq) -> None:
        m = self.models[r.model]
        if self.policy is None:
            if not m.cfg.resident or self._never_fits(m, r):
                return  # 沒有被服務，outcome 留著 None，算未達標
            self._reject_later(r)
            m.waiting.append(_Req(r, self.outcomes[r.request_id]))
            self._kick(self.gpus[m.cfg.gpu])
            return
        if self._never_fits(m, r):
            return
        self._reject_later(r)
        for name in self.policy.arrive(Pending(r.request_id, r.model, r.arrival_s, r.prompt_tokens, r.max_tokens)):
            self._wake(self.models[name])
        self._decide()

    def _reject_later(self, r: TraceReq) -> None:
        if self.cfg.reject_after_s is not None:
            self._at(r.arrival_s + self.cfg.reject_after_s, self._reject, r)

    def _reject(self, r: TraceReq) -> None:
        """到達後 reject_after_s 秒還沒回第一個字：還在 router 排隊的取消，已經送出的從模型拿掉、還回 KV（router 關掉連線，vLLM 中止它）。"""
        if self.outcomes[r.request_id].ttft_s is not None:
            return
        self.stats.rejected += 1
        if self.policy and self.policy.cancel(r.request_id):
            return
        m = self.models[r.model]
        for queue in (m.waiting, m.running):
            for req in queue:
                if req.trace is r:
                    queue.remove(req)
                    self._release(m, req)
                    if self.policy:
                        self.policy.finished(m.cfg.name, got_first_token=False)
                    self._try_wakes(self.gpus[m.cfg.gpu])
                    return

    def _tick(self) -> None:
        self._decide()
        # 流量結束、所有請求都送出也做完之後就不再決策。
        # 喚醒可能永遠等不到記憶體（佔著記憶體的模型不會被休眠），所以流量結束 DRAIN_S 秒後一律停止，沒做完的算未達標
        busy = self.policy.pending or any(self.policy.active.values())
        if self.now <= self.last_arrival or (busy and self.now <= self.last_arrival + DRAIN_S):
            self._at(self.now + POLICY_PERIOD_S, self._tick)

    def _decide(self) -> None:
        d = self.policy.decide(self.now)
        if self.budget:
            # 跟 router 的決策迴圈同樣的順序：先休眠、再換卡、再喚醒，最後送出請求
            for name in d.sleep:
                self._power(self.models[name], "sleep")
            for name, src, dst in d.migrate:
                self._migrate_budget(self.models[name], src, dst)
            for name in d.wake:
                self._power(self.models[name], "wake")
        else:
            for name in d.sleep:
                self._sleep(self.models[name])
        if self.cfg.mode == "paper-migrate":
            for note in d.notes:
                for name, _, dst in note.get("pending_migration", []):
                    self._migrate(self.models[name], dst)
        gpus = set()
        for request_id in d.dispatch:
            r = self.trace_by_id[request_id]
            m = self.models[r.model]
            m.waiting.append(_Req(r, self.outcomes[request_id]))
            gpus.add(m.cfg.gpu)
        for gpu in gpus:
            self._kick(self.gpus[gpu])

    # ---- 休眠與喚醒 ----

    def _sleep(self, m: _Model) -> None:
        gpu = self.gpus[m.cfg.gpu]
        if m in gpu.wake_queue:  # 還在等記憶體就被叫去睡：取消這次喚醒
            gpu.wake_queue.remove(m)
            return
        if not m.awake or m.running or m.waiting:
            return
        m.awake = m.ready = False
        self.stats.sleeps += 1
        self._try_wakes(gpu)

    def _migrate(self, m: _Model, dst: int) -> None:
        """搬到 dst。醒著且手上有請求的不搬（下一輪 Algorithm 1 還會再建議）；正在喚醒途中的也不搬。
        醒著但閒置的：在原卡休眠再搬。休眠中（含排隊等喚醒）的：權重本來就在主記憶體，直接改記到新卡，
        排隊中的請求跟著搬，到新卡再喚醒。"""
        src = self.gpus[m.cfg.gpu]
        name = m.cfg.name
        waking = m in src.wake_queue
        if m.running or (m.awake and not waking and (not m.ready or m.waiting or self.policy._busy(name))):
            return
        if waking:
            src.wake_queue.remove(m)
        elif m.awake:
            m.awake = m.ready = False
            self.stats.sleeps += 1
            self.policy.awake[name] = False
        queue = self.policy.queues[m.cfg.gpu]
        moved = [r for r in queue.pending if r.model_id == name]
        queue.pending = [r for r in queue.pending if r.model_id != name]
        self.policy.queues[dst].pending.extend(moved)
        src.models.remove(m)
        self.gpus[dst].models.append(m)
        m.cfg = replace(m.cfg, gpu=dst)
        self.policy.specs[name] = replace(self.policy.specs[name], gpu=dst)
        self.stats.migrations += 1
        if m.waiting or moved:
            self._wake(m)
        self._try_wakes(src)

    def _wake(self, m: _Model) -> None:
        if m.awake:
            return
        gpu = self.gpus[m.cfg.gpu]
        if m not in gpu.wake_queue:
            gpu.wake_queue.append(m)
        self._try_wakes(gpu)

    def _try_wakes(self, gpu: _Gpu) -> None:
        """權重要放得回卡上才喚醒；放不下就等別人的 KV 釋放或別人休眠。"""
        while gpu.wake_queue:
            m = gpu.wake_queue[0]
            need = m.weight_bytes + self.cfg.model_overhead_bytes
            if self.cfg.mode == "paper-migrate":
                self._make_room(gpu, need)
            if self._free_bytes(gpu) < need:
                return
            gpu.wake_queue.popleft()
            m.awake = True
            self.stats.wakes += 1
            self._at(self.now + WAKE_S[m.cfg.hf_name], self._wake_done, m)

    def _make_room(self, gpu: _Gpu, need: float) -> None:
        """paper-migrate 的讓位：空間不夠時，讓這張卡上手上沒有請求、最久沒收到請求的模型先休眠。
        只搬不讓位的話，搬過去的模型醒來時常常等不到空間（見 out/scale/summary.md）。"""
        idle = sorted((o for o in gpu.models if o.ready and not o.running and not o.waiting
                       and not self.policy._busy(o.cfg.name)),
                      key=lambda o: self.policy.last_arrival[o.cfg.name])
        for o in idle:
            if self._free_bytes(gpu) >= need:
                return
            o.awake = o.ready = False
            self.policy.awake[o.cfg.name] = False
            self.stats.sleeps += 1

    def _wake_done(self, m: _Model) -> None:
        m.ready = True
        self._kick(self.gpus[m.cfg.gpu])

    # ---- 超賣：照 router/server.py 執行 policy 決定的休眠、喚醒、搬卡 ----

    def _footprint(self, m: _Model) -> float:
        return m.weight_bytes + self.cfg.model_overhead_bytes

    def _power(self, m: _Model, action: str) -> None:
        """router 的 power()：這個模型的請求先等著（ready 清掉），動作排進它目前那張卡的隊伍。"""
        m.ready = False
        gpu = self.gpus[m.cfg.gpu]
        gpu.power.append(_PowerOp(action, m))
        self._run_power(gpu)

    def _run_power(self, gpu: _Gpu) -> None:
        if gpu.current is not None or not gpu.power:
            return
        op = gpu.current = gpu.power.popleft()
        m = op.model
        if op.action == "wake":
            self.stats.wakes += 1
            if op.ghost:
                gpu.ghost_bytes += self._footprint(m)
            else:
                m.awake = True
            if self._free_bytes(gpu) < 0:
                self.stats.overcommits += 1
            duration = WAKE_S[m.cfg.hf_name]
        else:
            self.stats.sleeps += 1
            duration = SLEEP_S[m.cfg.hf_name]
        self._at(self.now + duration, self._power_done, gpu, op)

    def _power_done(self, gpu: _Gpu, op: _PowerOp) -> None:
        gpu.current = None
        m = op.model
        if op.action == "sleep":
            if op.ghost:
                gpu.ghost_bytes -= self._footprint(m)
            else:
                m.awake = False
        elif not op.ghost:
            m.ready = True
        self._run_power(gpu)
        self._kick(gpu)

    def _migrate_budget(self, m: _Model, src: int, dst: int) -> None:
        """router 搬卡（#114）：policy 已經改記到 dst，原卡那份若醒著也已排了休眠。原卡那份的權重留在原卡，
        之後原卡隊伍裡這個模型的動作都只影響原卡記憶體；模型本身改記到 dst，請求跟著過去，等 policy 決定在新卡喚醒。"""
        old = self.gpus[src]
        if m.awake:
            old.ghost_bytes += self._footprint(m)
            m.awake = False
        for op in (*old.power, *([old.current] if old.current else [])):
            if op.model is m:
                op.ghost = True
        old.models.remove(m)
        self.gpus[dst].models.append(m)
        m.cfg = replace(m.cfg, gpu=dst, backup_gpu=src)
        m.ready = False
        self.stats.migrations += 1

    # ---- 運算 ----

    def _kick(self, gpu: _Gpu) -> None:
        if gpu.busy:
            return
        n = len(gpu.models)
        for k in range(n):
            m = gpu.models[(gpu.rr + k) % n]
            step = self._build_step(m)
            if step:
                gpu.rr = (gpu.rr + k + 1) % n
                gpu.busy = True
                decode, prefill = step
                tokens = sum(r.trace.prompt_tokens + r.generated for r in prefill)
                duration = (STEP_OVERHEAD_S[m.cfg.hf_name] + DECODE_COST_S * len(decode)
                            + tokens / m.prefill_tokens_per_s) * self.cfg.step_time_scale
                self._at(self.now + duration, self._step_done, gpu, m, decode, prefill)
                return

    def _build_step(self, m: _Model):
        if not m.ready or not (m.running or m.waiting):
            return None
        # 正在跑的請求這一步要多一格 token；空間不夠就搶占最後加入的
        decode = [r for r in m.running if r.prefilled]
        while True:
            grow = sum(r.need_blocks() - r.blocks for r in decode)
            if grow <= self._free_blocks(m) or not m.running:
                break
            victim = m.running.pop()
            self._release(m, victim)
            victim.prefilled = False
            victim.out.preempted += 1
            self.stats.preemptions += 1
            m.waiting.appendleft(victim)
            decode = [r for r in m.running if r.prefilled]
        for r in decode:
            self._alloc(m, r, r.need_blocks() - r.blocks)
        # 等待中的請求照先來後到放進來，前面的放不下後面的也不放（跟 vLLM 一樣）
        prefill, budget = [], MAX_BATCHED_TOKENS
        while m.waiting and len(m.running) < MAX_RUNNING:
            r = m.waiting[0]
            tokens = r.trace.prompt_tokens + r.generated
            need = r.need_blocks()
            if tokens > budget or need > self._free_blocks(m):
                break
            m.waiting.popleft()
            self._alloc(m, r, need)
            m.running.append(r)
            prefill.append(r)
            budget -= tokens
        if not decode and not prefill:
            return None
        return decode, prefill

    def _alloc(self, m: _Model, r: _Req, blocks: int) -> None:
        r.blocks += blocks
        m.used_blocks += blocks

    def _release(self, m: _Model, r: _Req) -> None:
        m.used_blocks -= r.blocks
        r.blocks = 0

    def _step_done(self, gpu: _Gpu, m: _Model, decode: list, prefill: list) -> None:
        gpu.busy = False
        # 這一步進行中被拒絕（_reject）的請求已經拿掉了，不再算
        running = {id(r) for r in m.running}
        prefill = [r for r in prefill if id(r) in running]
        decode = [r for r in decode if id(r) in running]
        for r in prefill:
            r.prefilled = True
            r.generated += 1  # prefill 的同時產生下一個 token；被搶占後重算也一樣
            if r.out.ttft_s is None:
                r.out.ttft_s = self.now - r.out.arrival_s + REQUEST_OVERHEAD_S
                if self.policy:
                    self.policy.first_token(m.cfg.name)
        for r in decode:
            r.generated += 1
        done = [r for r in m.running if r.generated >= r.trace.max_tokens]
        for r in done:
            m.running.remove(r)
            self._release(m, r)
            r.out.finish_s = self.now
            if self.policy:
                self.policy.finished(m.cfg.name, got_first_token=True)
        if done:
            self._try_wakes(gpu)
        self._kick(gpu)


def simulate(cfg: SimConfig, models: list[ModelCfg], trace: list[TraceReq]) -> SimStats:
    return Simulation(cfg, models, trace).run()


def summarize(stats: SimStats, ttft_slo_s: float) -> dict:
    """跟 #16 的 results.csv 同樣的指標。沒回第一個字的請求算未達標，TTFT 分位數只算有回的。"""
    outs = stats.outcomes
    ttfts = sorted(o.ttft_s for o in outs if o.ttft_s is not None)
    met = sum(1 for o in outs if o.ttft_s is not None and o.ttft_s <= ttft_slo_s)

    def pct(p: float) -> float | None:
        return ttfts[min(len(ttfts) - 1, int(p * len(ttfts)))] if ttfts else None

    return {
        "total": len(outs),
        "served": len(ttfts),
        "ttft_slo_attainment": met / len(outs) if outs else 0.0,
        "ttft_p50_s": pct(0.5),
        "ttft_p95_s": pct(0.95),
        "sleeps": stats.sleeps,
        "wakes": stats.wakes,
        "preemptions": stats.preemptions,
        "migrations": stats.migrations,
        "rejected": stats.rejected,
        "overcommits": stats.overcommits,
    }
