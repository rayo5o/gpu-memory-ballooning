#!/bin/bash
# 量模型從休眠到能回應要多久（issue #8）：5 億到 70 億參數四種大小，各做 5 次「休眠 → 喚醒 → 回應」，
# 對照組是同一個模型從零啟動到回應，也做 5 次。細節見 measure.py。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-wake-latency
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
set -uo pipefail  # 不用 -e：某個模型失敗（例如權重還沒下載）也要繼續量下一個

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1

# 簡稱 模型；同一系列才能只比大小
MODELS="0.5B:Qwen/Qwen2.5-0.5B-Instruct
1.5B:Qwen/Qwen2.5-1.5B-Instruct
3B:Qwen/Qwen2.5-3B-Instruct
7B:Qwen/Qwen2.5-7B-Instruct"

any_failed=0
for entry in $MODELS; do
  name=${entry%%:*} model=${entry#*:}
  echo "[$(date +%T)] 開始 $name（$model）"
  if ! python3 experiments/wake-latency/measure.py --model "$model" --name "$name" --out "$RESULT_DIR"; then
    echo "[$(date +%T)] $name 失敗，見 $RESULT_DIR/server_${name}_*.log"
    any_failed=1
  fi
done
exit $any_failed
