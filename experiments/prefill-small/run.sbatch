#!/bin/bash
# 量 0.5B、1.5B 處理輸入（prefill）的速度（issue #170），給 router 的 MODEL_TABLE 用。
# 做法與 #102、#105 量 3B、7B 相同：沿用 experiments/oversub-prep/prefill.py，單一請求、6 種輸入長度、各 5 輪。
# 量完用 fit.py 算迴歸斜率，寫到 prefill_fit.csv。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-prefill-small
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
set -uo pipefail  # 不用 -e：一個模型失敗也要量另一個

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1

any_failed=0
for entry in 0.5B:Qwen/Qwen2.5-0.5B-Instruct 1.5B:Qwen/Qwen2.5-1.5B-Instruct; do
  echo "[$(date +%T)] 開始量 ${entry%%:*}"
  if ! python3 experiments/oversub-prep/prefill.py --model "${entry#*:}" --name "${entry%%:*}" --out "$RESULT_DIR"; then
    echo "[$(date +%T)] ${entry%%:*} prefill 量測失敗，見 server_prefill_${entry%%:*}.log"; any_failed=1
  fi
  sleep 10  # 等上一個伺服器把顯示卡記憶體放掉
done

if [ -f "$RESULT_DIR/prefill.csv" ]; then
  python3 experiments/prefill-small/fit.py "$RESULT_DIR/prefill.csv" | tee "$RESULT_DIR/prefill_fit.csv" || any_failed=1
fi
exit $any_failed
