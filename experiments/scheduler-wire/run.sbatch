#!/bin/bash
# 把排程器接到 4 張卡上的 vLLM：排程器決定誰休眠，再對醒著的模型跑一份短流量。
# 親手送出，不走自動 runner。輸出寫到 RESULT_DIR。
#SBATCH --job-name=issue15-wire
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:00:00
#SBATCH --output=/work/mikume/issue15/slurm-%j.out
set -euo pipefail

source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1
cd /work/mikume/issue15
export RESULT_DIR=/work/mikume/issue15/results/${SLURM_JOB_ID}
mkdir -p "$RESULT_DIR"
python experiments/scheduler-wire/wire.py
echo WIRE_DONE
