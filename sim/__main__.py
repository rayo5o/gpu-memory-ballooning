"""跑模擬，結果寫成 CSV。

用法（在 repo 根目錄）：
  python3 -m sim calibrate   4 卡校準：照 #16 主實驗的設定與四種播放速度，跟真實結果對照
  python3 -m sim scale       推算：64 個模型、卡數 6 到 32（論文圖 9a 的格式），以及卡數、模型、流量一起等比例放大
輸出到 sim/out/<calibrate|scale>/results.csv，再用 python3 sim/plot.py 畫圖。
"""

import argparse

from .engine import MODES
from .runs import (CALIBRATION_MODES, MIGRATION_THRESHOLDS, MODELS_PER_GPU, OUT, PROPORTIONAL_GPUS, ROUND_LARGE_KV, SEEDS,
                   SPEEDUPS, SWEEP_COPIES, SWEEP_GPUS, calibrate_one, run_all, scale_one)


def variants():
    """(做法, 搬移門檻)：只有 paper-migrate 會真的搬卡，所以只有它試多種門檻。"""
    for m in MODES:
        for t in (MIGRATION_THRESHOLDS if m == "paper-migrate" else (0,)):
            yield m, t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["calibrate", "scale"])
    args = ap.parse_args()
    if args.what == "calibrate":
        jobs = [(m, r, s) for m in CALIBRATION_MODES for r in ROUND_LARGE_KV for s in SPEEDUPS]
        run_all(calibrate_one, jobs, OUT / "calibrate" / "results.csv")
    else:
        jobs = [("sweep", g, SWEEP_COPIES, seed, m, t) for g in SWEEP_GPUS for seed in SEEDS for m, t in variants()]
        jobs += [("proportional", g, g * MODELS_PER_GPU // 8, seed, m, t)
                 for g in PROPORTIONAL_GPUS for seed in SEEDS for m, t in variants()]
        run_all(scale_one, jobs, OUT / "scale" / "results.csv")


if __name__ == "__main__":
    main()
