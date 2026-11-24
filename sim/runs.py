"""各組模擬的設定與單次執行；__main__.py 平行呼叫這裡的函式（Windows 的多程序不能用 __main__ 裡的函式）。"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .engine import SimConfig, simulate, summarize
from .workload import calibration_models, load_trace, scaled_models, scaled_trace

OUT = Path(__file__).resolve().parent / "out"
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


def run_all(fn, jobs, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = list(pool.map(fn, jobs))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"寫出 {path}（{len(rows)} 筆）")
