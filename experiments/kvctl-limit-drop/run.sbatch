#!/bin/bash
# kvctl-limit 的補測（issue #175）：A 中途變閒時，調低 A 的上限比 kvcached 自己還，能多幫 B 多少。
# #210 負載過重，A 一直積壓請求、從沒空檔，只證明「極忙時調上限無效」。
# 這裡 A 前 90 秒每秒 3 個（接近它每秒約 2.7 個的處理量，記憶體用滿但不大量積壓），
# 第 90 秒起降到每秒 2 個（約需 6.6 GB，介於新上限約 5 GB 和原本約 10 GB 之間，上限才壓得到）；B 一直每秒 6 個。
# limit 組在第 90 秒把 A 的上限壓到當下用量一半，control 組不調。流程、記錄方式、檢查都和 experiments/kvctl-limit 一樣。
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-kvctl-limit-drop
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
RATE=6 LIMIT_AT=90 TRACE_ARGS="--a-rate 3 --a-drop-at 90 --a-drop-rate 2" exec bash experiments/kvctl-limit/run.sbatch
