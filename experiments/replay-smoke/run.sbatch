#!/bin/bash
# issue #12 的功能驗收：相同短流量對假伺服器與真實模型各重播 3 次，不比較效能。
#SBATCH --job-name=vt-replay-smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:15:00
set -euo pipefail
RESULT_DIR=${RESULT_DIR:?請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
python experiments/replay-smoke/run.py --backend mock --out-dir "$RESULT_DIR/mock"
python experiments/replay-smoke/run.py --backend gpu --out-dir "$RESULT_DIR/gpu"
python experiments/replay-smoke/check.py "$RESULT_DIR"
