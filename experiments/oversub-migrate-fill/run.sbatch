#!/bin/bash
# 補跑 oversub-migrate（issue #114）被中斷的輪次：#140 跑完 15 輪裡的 12 輪後，機器要讓給別人用而被取消，
# 只差第 3 輪的 fixed、migrate_lo、naive。設定、模型、流量都跟 experiments/oversub-migrate/run.sbatch 完全相同，
# 只用 RUNS 指定要跑的輪次（順序照原本第 3 輪）。分析時把這次的 3 輪和 #140 的 12 輪合在一起。
#SBATCH --job-name=vt-oversub-fill
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=02:30:00
RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
export RUNS="fixed:3 migrate_lo:3 naive:3"
exec bash experiments/oversub-migrate/run.sbatch
