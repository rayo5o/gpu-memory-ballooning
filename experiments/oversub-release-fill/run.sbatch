#!/bin/bash
# 補跑 oversub-release（issue #173）被中斷的輪次：#192 跑了 1 小時 30 分後，GPU4 要讓給別人用而取消，
# naive 第 1 輪、heat_t50 第 1、2 輪已完整跑完；naive 第 2 輪只跑完 1 倍速，整輪重跑（每輪開頭會重開全部模型，
# 只補後三種倍速的話起始狀態跟其他輪不同）。設定、模型、流量都跟 experiments/oversub-release/run.sbatch 完全相同，
# 只用 RUNS 指定要跑的輪次。
# 第二次補跑（#200 之後）：#200 補完 naive 第 2、3 輪，heat_t50 第 3 輪因 launch 啟動程式當掉沒跑（#202 已修），
# 這次只跑 heat_t50 第 3 輪。分析時把 #192、#200 和這次合在一起，每種做法 3 輪。
#SBATCH --job-name=vt-oversub-release-fill
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=01:00:00
RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
export RUNS="heat_t50:3"
exec bash experiments/oversub-release/run.sbatch
