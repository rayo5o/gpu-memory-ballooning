#!/bin/bash
# 換壓測強度重跑 release-idle（issue #78 的延伸）：每秒 10 個和 80 個請求（release-idle 已跑過每秒 40 個）。
# 問題：壓測越強，PyTorch 壓測後留著的記憶體會不會越多？還回去之後第二波要重新借，會不會開始變慢？
# 流程、對照組和記錄方式都跟 experiments/release-idle 一樣，這裡只設 RATES 再交給它執行。
# 2 種強度 x 2 種設定（control、release）x 3 輪 = 12 輪，資料夾名稱是 <設定>-r<強度>-<輪>。
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-release-load
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:30:00

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
RATES="10 80" exec bash experiments/release-idle/run.sbatch
