#!/bin/bash
# 量模型換到另一張卡要多久、換卡期間的請求要等多久（issue #113）：5 億到 70 億參數四種大小，
# 每種做法（原地喚醒對照組、叫醒新卡上的備份、在新卡從頭開模型三種情況、level 2 備份探索）各 5 次。
# 細節見 measure.py。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-switch-cost
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:15:00
set -uo pipefail  # 不用 -e：某個模型失敗也要繼續量下一個

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
GPUS=${CUDA_VISIBLE_DEVICES:-0,1}  # 第一張當原本的卡，第二張當搬過去的新卡

# 簡稱 模型；同一系列才能只比大小，跟 wake-latency 一樣
MODELS="0.5B:Qwen/Qwen2.5-0.5B-Instruct
1.5B:Qwen/Qwen2.5-1.5B-Instruct
3B:Qwen/Qwen2.5-3B-Instruct
7B:Qwen/Qwen2.5-7B-Instruct"

any_failed=0
for entry in $MODELS; do
  name=${entry%%:*} model=${entry#*:}
  echo "[$(date +%T)] 開始 $name（$model）"
  if ! python3 experiments/switch-cost/measure.py --model "$model" --name "$name" --gpus "$GPUS" --out "$RESULT_DIR"; then
    echo "[$(date +%T)] $name 失敗，見 $RESULT_DIR/server_${name}_*.log"
    any_failed=1
  fi
done
exit $any_failed
