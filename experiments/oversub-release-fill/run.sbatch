#!/bin/bash
# 補跑 oversub-release（issue #173）被中斷的輪次：#192 跑了 1 小時 30 分後，GPU4 要讓給別人用而取消，
# naive 第 1 輪、heat_t50 第 1、2 輪已完整跑完；naive 第 2 輪只跑完 1 倍速，整輪重跑（每輪開頭會重開全部模型，
# 只補後三種倍速的話起始狀態跟其他輪不同）。設定、模型、流量都跟 experiments/oversub-release/run.sbatch 完全相同，
# 只用 RUNS 指定要跑的輪次。分析時把這次的 3 輪和 #192 的 3 輪合在一起。
#SBATCH --job-name=vt-oversub-release-fill
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=02:30:00
# 台灣時間 2026-11-27 05:00 才開始（GPU4 的時鐘是 UTC）：照過去 3 週的紀錄，這個時段別人送 job 最少，
# 我們佔住 4 張卡的 1 小時 15 分最不會擋到人。時間過了之後再送，會直接開始
#SBATCH --begin=2026-11-26T21:00:00
RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
export RUNS="naive:2 heat_t50:3 naive:3"
exec bash experiments/oversub-release/run.sbatch
