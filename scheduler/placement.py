"""Prism §6.1 Algorithm 1：依 SLO 加權 KV 成長率進行貪婪放置。"""

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


def number(value: float, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} 必須是有限數值")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} 必須{'大於' if positive else '不小於'} 0")


def identity(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必須是非空字串")


@dataclass(frozen=True)
class GPU:
    gpu_id: int
    capacity_bytes: float
    reserve_bytes: float = 0

    def __post_init__(self) -> None:
        if type(self.gpu_id) is not int or self.gpu_id < 0:
            raise ValueError("gpu_id 必須是非負整數")
        number(self.capacity_bytes, "capacity_bytes", positive=True)
        number(self.reserve_bytes, "reserve_bytes")
        if self.reserve_bytes >= self.capacity_bytes:
            raise ValueError("reserve_bytes 必須小於 capacity_bytes")


@dataclass(frozen=True)
class Model:
    model_id: str
    weight_bytes: float
    token_rate: float
    kv_bytes_per_token: float
    tpot_slo_s: float
    current_gpu: int | None = None
    shard_group: str | None = None
    allowed_gpus: tuple[int, ...] | None = None  # 只能放這些卡（router 搬卡只能搬到有備份的卡，#114）；None 不限

    def __post_init__(self) -> None:
        identity(self.model_id, "model_id")
        number(self.weight_bytes, "weight_bytes", positive=True)
        number(self.token_rate, "token_rate")
        number(self.kv_bytes_per_token, "kv_bytes_per_token", positive=True)
        number(self.tpot_slo_s, "tpot_slo_s", positive=True)
        number(self.demand, "加權 KV 成長率")
        if self.current_gpu is not None and (type(self.current_gpu) is not int or self.current_gpu < 0):
            raise ValueError("current_gpu 必須是非負整數或 None")
        if self.shard_group is not None:
            identity(self.shard_group, "shard_group")
        if self.allowed_gpus is not None and not self.allowed_gpus:
            raise ValueError("allowed_gpus 不能是空的")

    @property
    def demand(self) -> float:
        return self.token_rate * self.kv_bytes_per_token / self.tpot_slo_s


@dataclass(frozen=True)
class PlacementPlan:
    assignments: dict[str, int]
    unplaced: dict[str, str]
    shared_kv_bytes: dict[int, float]
    kvpr: dict[int, float]
    migrations: tuple[tuple[str, int, int], ...]


def place_models(
    models: Iterable[Model], gpus: Iterable[GPU], *, migration_threshold: float = 0,
    score_mode: str = "paper",
) -> PlacementPlan:
    """回傳目標配置，不呼叫 CUDA、休眠、喚醒或搬移。

    paper 使用 Algorithm 1 第 6 行的「加入前」KVPR；projected 是明確標記的延伸，
    改比較加入模型後的 KVPR。每次依完整模型快照從零重建，不能只傳本輪新增模型。
    """
    models, gpus = list(models), list(gpus)
    number(migration_threshold, "migration_threshold")
    if score_mode not in {"paper", "projected"}:
        raise ValueError("score_mode 必須是 paper 或 projected")
    if not gpus or len({g.gpu_id for g in gpus}) != len(gpus):
        raise ValueError("GPU 清單不能空白或有重複 gpu_id")
    if len({m.model_id for m in models}) != len(models):
        raise ValueError("model_id 不可重複")
    shared = {g.gpu_id: g.capacity_bytes - g.reserve_bytes for g in gpus}
    if any(m.current_gpu is not None and m.current_gpu not in shared for m in models):
        raise ValueError("current_gpu 不在 GPU 清單內")
    demand = dict.fromkeys(shared, 0.0)
    assigned: dict[str, int] = {}
    unplaced: dict[str, str] = {}
    group_gpus: dict[str, set[int]] = {}
    migrations = []
    for model in sorted(models, key=lambda m: (-m.demand, m.model_id)):
        occupied = group_gpus.get(model.shard_group, set()) if model.shard_group else set()
        # 保留正的 KV 空間；等於容量仍無法服務。reserve_bytes 可扣除 runtime/buffer 預算。
        feasible = [i for i in shared if i not in occupied and shared[i] > model.weight_bytes
                    and (model.allowed_gpus is None or i in model.allowed_gpus)]
        if not feasible:
            unplaced[model.model_id] = "沒有同時符合權重容量、KV 空間與分片反親和性的 GPU"
            continue

        def score(i: int) -> float:
            if score_mode == "projected":
                return (demand[i] + model.demand) / (shared[i] - model.weight_bytes)
            return demand[i] / shared[i]

        best = min(feasible, key=lambda i: (score(i), i))
        current = model.current_gpu
        if current in feasible and score(current) - score(best) <= migration_threshold:
            best = current
        assigned[model.model_id] = best
        demand[best] += model.demand
        shared[best] -= model.weight_bytes
        if model.shard_group:
            group_gpus.setdefault(model.shard_group, set()).add(best)
        if current is not None and current != best:
            migrations.append((model.model_id, current, best))
    return PlacementPlan(assigned, unplaced, shared,
                         {i: demand[i] / shared[i] for i in shared}, tuple(migrations))
