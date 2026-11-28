"""各組模擬的設定與單次執行；__main__.py 平行呼叫這裡的函式（Windows 的多程序不能用 __main__ 裡的函式）。"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .engine import GiB, SimConfig, simulate, summarize
from .workload import calibration_models, load_trace, oversub_models, oversub_trace, scaled_models, scaled_trace

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "out"
SCALE_MODES = ("fixed", "kvcached", "paper", "author", "paper-migrate")  # 推算用的做法，都不設記憶體預算
SPEEDUPS = (2, 4, 8, 16)  # 跟 #16 相同
# #16 三輪的 fixed 大模型 KV 容量（vLLM 啟動紀錄）：第 1 輪 18,128 個 token，第 2、3 輪 44,016 個
ROUND_LARGE_KV = {1: 18_128, 2: 44_016, 3: 44_016}
# 校準只跑 #16 真實跑過的四種做法；paper-migrate 是延伸，沒有真實結果可對照
CALIBRATION_MODES = ("fixed", "kvcached", "paper", "author")
SEEDS = (1, 2, 3)
SCALE_SPEEDUP = 8
SWEEP_COPIES = 8  # 8 條流量 × 8 份 = 64 個模型，接近論文大規模實驗的 58 個
SWEEP_GPUS = (6, 8, 10, 12, 16, 24, 32)
PROPORTIONAL_GPUS = (4, 8, 16, 32)
MODELS_PER_GPU = 6  # 等比例放大時平均每張卡幾個模型
# paper-migrate 試的搬移門檻：0 是原本的設定（模型會一直被搬來搬去），0.003、0.1 跟真機 #146 相同。其他做法都用 0
MIGRATION_THRESHOLDS = (0, 0.003, 0.1)

# 超賣校準（#169）。三組設定都跟真機相同：每張卡給醒著的模型 22 GiB（#164 是 20 GiB）、每個醒著的模型另算 0.5 GiB，
# 4 張卡的兩組另外等超過 10 秒就拒絕（--reject-after-s 10）
OVERSUB_SPEEDUPS = (1, 2, 4, 8)
# 每一步的時間乘數：1.0 是主要結果；0.9、1.1 看結果對運算速度多敏感（模擬的每字時間跟真機差約 10%）
OVERSUB_STEP_SCALES = (0.9, 1.0, 1.1)
_X2 = {"usable_bytes": 22 * GiB}
_X4 = {"usable_bytes": 22 * GiB, "reject_after_s": 10}
_X4_20 = {"usable_bytes": 20 * GiB, "reject_after_s": 10}
R110 = "20261102-1247-main-oversub-110/results.csv"
R152 = "20261105-1132-main-heat-152/results.csv"
R146 = "20261105-0903-oversub-migrate-fill-146/combined.csv"  # #140 的 12 輪加 #146 補跑的 3 輪
R164 = "20261105-2208-oversub-heat-164/results.csv"
# (設定名稱, 模型設定, 做法標籤（= 真機 results.csv 的 mode）, sim 的做法, SimConfig 的其他參數, 有沒有備份, 真機結果)
OVERSUB_CASES = (
    ("5090x2", "5090x2", "fixed", "fixed", _X2, False, R110),
    ("5090x2", "5090x2", "naive", "naive", _X2, False, R110),
    ("5090x2", "5090x2", "paper", "paper", _X2, False, R110),
    ("5090x2", "5090x2", "author", "author", _X2, False, R110),
    ("5090x2", "5090x2", "heat_t20", "heat", {**_X2, "heat_threshold": 0.2}, False, R152),
    ("5090x2", "5090x2", "heat_t50", "heat", {**_X2, "heat_threshold": 0.5}, False, R152),
    ("5090x2", "5090x2", "heat_t100", "heat", {**_X2, "heat_threshold": 1.0}, False, R152),
    ("5090x4", "5090x4", "fixed", "fixed", _X4, False, R146),
    ("5090x4", "5090x4", "naive", "naive", _X4, False, R146),
    ("5090x4", "5090x4", "paper", "paper", _X4, False, R146),
    ("5090x4", "5090x4", "migrate_lo", "paper", {**_X4, "migration_threshold": 0.003}, True, R146),
    ("5090x4", "5090x4", "migrate_hi", "paper", {**_X4, "migration_threshold": 0.1}, True, R146),
    ("5090x4-20GiB", "5090x4", "naive", "naive", _X4_20, False, R164),
    ("5090x4-20GiB", "5090x4", "heat_t20", "heat", {**_X4_20, "heat_threshold": 0.2}, False, R164),
    ("5090x4-20GiB", "5090x4", "heat_t50", "heat", {**_X4_20, "heat_threshold": 0.5}, False, R164),
    ("5090x4-20GiB", "5090x4", "heat_t100", "heat", {**_X4_20, "heat_threshold": 1.0}, False, R164),
)


def calibrate_one(args):
    mode, rnd, speedup = args
    stats = simulate(SimConfig(mode), calibration_models(ROUND_LARGE_KV[rnd]), load_trace(time_scale=1 / speedup))
    return {"mode": mode, "round": rnd, "speedup": speedup, **summarize(stats, 2.0)}


def scale_one(args):
    scenario, n_gpus, copies, seed, mode, threshold = args
    trace, _ = scaled_trace(copies, seed, 1 / SCALE_SPEEDUP)
    stats = simulate(SimConfig(mode, migration_threshold=threshold), scaled_models(trace, n_gpus), trace)
    return {"scenario": scenario, "gpus": n_gpus, "models": copies * 8, "speedup": SCALE_SPEEDUP,
            "seed": seed, "mode": mode, "migration_threshold": threshold, **summarize(stats, 2.0)}


def real_result(rel_path: str, mode: str, speedup: int) -> dict:
    """真機 3 輪（#146 是 15 輪）平均的 2 秒達標比例與拒絕比例。results.csv 的 speedup 欄就是倍速。"""
    with open(ROOT / "results" / rel_path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == mode and int(float(r["speedup"])) == speedup]
    if not rows:
        raise ValueError(f"{rel_path} 沒有 {mode} 的 {speedup} 倍速結果")
    total = sum(int(r["total"]) for r in rows)
    rejected = sum(int(r.get("rejected") or 0) for r in rows)
    return {"real_rounds": len(rows),
            "real_attainment": sum(float(r["ttft_slo_attainment"]) for r in rows) / len(rows),
            "real_rejected_ratio": rejected / total}


def oversub_one(args):
    case, speedup, step_scale = args
    setup, models_setup, label, mode, extra, backups, real_path = OVERSUB_CASES[case]
    models = oversub_models(models_setup, fixed=mode == "fixed", backups=backups)
    stats = simulate(SimConfig(mode, step_time_scale=step_scale, **extra), models,
                     oversub_trace(models_setup, 1 / speedup))
    sim = summarize(stats, 2.0)
    real = real_result(real_path, label, speedup)
    return {"setup": setup, "mode": label, "speedup": speedup, "step_time_scale": step_scale,
            "sim_attainment": sim["ttft_slo_attainment"], **real,
            "diff_pp": round((sim["ttft_slo_attainment"] - real["real_attainment"]) * 100, 2),
            "sim_rejected_ratio": sim["rejected"] / sim["total"], **sim}


def run_all(fn, jobs, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = list(pool.map(fn, jobs))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"寫出 {path}（{len(rows)} 筆）")
