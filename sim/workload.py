"""模擬用的模型配置與流量。

calibration_*  照 #16 主實驗：8 個模型擠在 2 張卡，重播 traces/real-4gpu.jsonl。
scaled_*       放大到更多張卡：把 real-4gpu 的 8 條模型流量各複製多份、每份把時間錯開，模型大小混用 0.5B 到 7B。
oversub_*      照超賣實驗（#169）：直接讀 experiments/ 裡真機用的模型設定檔，每卡 2 個 7B + 2 個 3B。
"""

import json
import random
import re
from pathlib import Path

from router.__main__ import MODEL_TABLE

from .engine import BLOCK_TOKENS, GiB, ModelCfg, TraceReq

ROOT = Path(__file__).resolve().parent.parent
REAL_4GPU = ROOT / "traces" / "real-4gpu.jsonl"
SMALL, LARGE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
MID, BIG = "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"

# #16 的分卡（experiments/main-baseline/models.yaml）：*-0 與 *-3 在第 0 張、*-1 與 *-2 在第 1 張
CALIBRATION_GPU = {"large-0": 0, "small-0": 0, "large-3": 0, "small-3": 0,
                   "large-1": 1, "small-1": 1, "large-2": 1, "small-2": 1}
# #16 fixed 模式每個模型切 16%（gpu_memory_utilization: 0.16）
FIXED_FRACTION = 0.16

REAL_8GPU = ROOT / "traces" / "real-8gpu.jsonl"
EXPERIMENTS = ROOT / "experiments"
# 超賣實驗的設定：(流量檔, 動態做法的模型設定, 固定切分的模型設定, 有備份的模型設定)
OVERSUB_SETUPS = {
    "5090x2": (REAL_4GPU, "main-oversub/models.yaml", "main-oversub/fixed.yaml", None),  # #110、#152
    "5090x4": (REAL_8GPU, "oversub-migrate/models.yaml", "oversub-migrate/fixed.yaml",
               "oversub-migrate/migrate.yaml"),  # #146、#164
}
# 固定切分 7B 切 0.6、3B 切 0.3 時 vLLM 回報的 KV 容量（#110、#140 的 fixed-1 啟動紀錄）
OVERSUB_FIXED_KV = {BIG: 65_536, MID: 75_920}
_MODEL_LINE = re.compile(r"\{name: ([^,}]+), model: ([^,}]+), gpu: (\d+)(?:, backup_of: ([^,}]+))?")


def load_trace(path: Path = REAL_4GPU, time_scale: float = 1.0) -> list[TraceReq]:
    """time_scale 跟重播程式的 --time-scale 相同：0.5 是兩倍速。"""
    reqs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            reqs.append(TraceReq(r["request_id"], r["model"], r["arrival_s"] * time_scale,
                                 r["prompt_tokens"], r["max_tokens"]))
    return reqs


def fixed_kv_tokens(hf_name: str, fraction: float, overhead_bytes: float) -> int:
    """fixed 模式下一個模型分到的 KV token 數：額度扣掉權重與開銷。"""
    weight, kv, _ = MODEL_TABLE[hf_name]
    room = fraction * 32 * GiB - weight - overhead_bytes
    return max(0, int(room // kv) // BLOCK_TOKENS * BLOCK_TOKENS)


def calibration_models(large_fixed_kv_tokens: int | None = None,
                       overhead_bytes: float = 1 * GiB) -> list[ModelCfg]:
    """large_fixed_kv_tokens 可以直接指定大模型在 fixed 的 KV 容量，用來重現 #16 第 1 輪（18,128）與第 2、3 輪（44,016）。"""
    models = []
    for name, gpu in CALIBRATION_GPU.items():
        hf = LARGE if name.startswith("large") else SMALL
        kv = fixed_kv_tokens(hf, FIXED_FRACTION, overhead_bytes)
        if large_fixed_kv_tokens is not None and hf == LARGE:
            kv = large_fixed_kv_tokens
        models.append(ModelCfg(name, hf, gpu, True, kv))
    return models


def scaled_trace(copies: int, seed: int, time_scale: float) -> tuple[list[TraceReq], dict[str, str]]:
    """把 real-4gpu 的每條模型流量複製 copies 份，第 2 份起整條流量循環平移一個隨機時間（600 秒內），
    保留每個模型的忽冷忽熱與冷熱模型的差距，但熱門的時段錯開。回傳流量與「新模型名稱 → 原始流量名稱」。

    模型大小：原本的 small-* 一律 0.5B；large-* 的各份依序輪流用 1.5B、3B、7B，讓大模型也有冷有熱。
    """
    base = load_trace()
    duration = 600.0
    rng = random.Random(seed)
    streams = sorted({r.model for r in base})
    origin, reqs = {}, []
    for c in range(copies):
        for s in streams:
            name = f"{s}-c{c}"
            origin[name] = s
            shift = 0.0 if c == 0 else rng.uniform(0, duration)
            for r in base:
                if r.model == s:
                    t = (r.arrival_s + shift) % duration
                    reqs.append(TraceReq(f"{r.request_id}-c{c}", name, t * time_scale, r.prompt_tokens, r.max_tokens))
    return reqs, origin


def scaled_hf_name(name: str) -> str:
    stream, copy = name.rsplit("-c", 1)
    if stream.startswith("small"):
        return SMALL
    return (LARGE, MID, BIG)[int(copy) % 3]


def scaled_models(trace: list[TraceReq], n_gpus: int, overhead_bytes: float = 1 * GiB,
                  min_kv_bytes: float = 0.5 * GiB) -> list[ModelCfg]:
    """所有做法共用同一份分卡，差別只在記憶體怎麼用：

    1. 照請求數由多到少，每個模型放到目前權重總和最小的卡（讓每張卡的權重差不多）
    2. 每張卡依請求數由多到少，權重、開銷加上至少 min_kv_bytes 的 KV 放得下就算常駐，放不下的不常駐
       （fixed、kvcached 無法服務它；paper、author 讓它先休眠，有請求再喚醒）
    3. fixed：常駐模型把剩下的空間平分當各自的 KV
    """
    counts: dict[str, int] = {}
    for r in trace:
        counts[r.model] = counts.get(r.model, 0) + 1
    order = sorted(counts, key=lambda n: (-counts[n], n))
    weight_sum = [0.0] * n_gpus
    gpu_of = {}
    for name in order:
        g = min(range(n_gpus), key=lambda i: (weight_sum[i], i))
        gpu_of[name] = g
        weight_sum[g] += MODEL_TABLE[scaled_hf_name(name)][0]
    models = []
    for g in range(n_gpus):
        names = [n for n in order if gpu_of[n] == g]
        used, resident = 0.0, []
        for n in names:
            need = MODEL_TABLE[scaled_hf_name(n)][0] + overhead_bytes + min_kv_bytes
            if used + need <= 32 * GiB:
                used += need - min_kv_bytes
                resident.append(n)
        share = (32 * GiB - used) / len(resident) if resident else 0
        for n in names:
            hf = scaled_hf_name(n)
            kv = int(share // MODEL_TABLE[hf][1]) // BLOCK_TOKENS * BLOCK_TOKENS if n in resident else 0
            models.append(ModelCfg(n, hf, g, n in resident, kv))
    return models


def read_models(rel_path: str) -> list[tuple[str, str, int, str | None]]:
    """讀 experiments/ 底下的模型設定檔，回傳每個模型的 (名稱, 模型, 卡, 是誰的備份)。設定檔每個模型一行 {name: ..., model: ..., gpu: ...}。"""
    rows = []
    for line in (EXPERIMENTS / rel_path).read_text(encoding="utf-8").splitlines():
        match = _MODEL_LINE.search(line)
        if match and not line.lstrip().startswith("#"):
            name, hf, gpu, backup_of = match.groups()
            rows.append((name.strip(), hf.strip(), int(gpu), backup_of.strip() if backup_of else None))
    return rows


def oversub_models(setup: str, fixed: bool = False, backups: bool = False) -> list[ModelCfg]:
    """超賣實驗的模型。動態做法：全部模型一開始都睡著（launch.py 的 sleep_after_start），由 router 決定誰醒；
    backups=True 時照 migrate.yaml 記下哪些模型在別張卡有備份。fixed：fixed.yaml 列的模型常駐、KV 容量固定，
    其他模型沒有放上卡（resident=False），請求算失敗。"""
    _, models_path, fixed_path, backup_path = OVERSUB_SETUPS[setup]
    every = read_models(models_path)
    if fixed:
        placed = {name: gpu for name, _, gpu, _ in read_models(fixed_path)}
        return [ModelCfg(name, hf, placed.get(name, gpu), name in placed, OVERSUB_FIXED_KV[hf] if name in placed else 0)
                for name, hf, gpu, _ in every]
    backup_gpu = {}
    if backups:
        backup_gpu = {of: gpu for _, _, gpu, of in read_models(backup_path) if of is not None}
    return [ModelCfg(name, hf, gpu, resident=False, backup_gpu=backup_gpu.get(name)) for name, hf, gpu, _ in every]


def oversub_trace(setup: str, time_scale: float) -> list[TraceReq]:
    return load_trace(OVERSUB_SETUPS[setup][0], time_scale)
