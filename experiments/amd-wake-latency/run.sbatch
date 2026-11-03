#!/bin/bash
# 在 1 張 Radeon AI PRO R9700 上量休眠與喚醒（issue #115），對照 #8 的 5090。
# 0.5B、1.5B、3B、7B 各 5 次「休眠 → 喚醒 → 回應」，對照組是同一個模型從零啟動 5 次。
# 預期與什麼代表預期錯了，寫在 issue #115。細節見 measure.py。輸出一律寫到 $RESULT_DIR。
# 環境沿用 #18 已裝好的 ROCm vLLM 0.27（/work/mikume/amd-r9700）。共用的 CUDA 環境在這張卡上不能用。
#SBATCH --job-name=vt-amd-wake
#SBATCH --partition=amd
#SBATCH --account=compute
#SBATCH --gres=gpu:amd:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -uo pipefail  # 不用 -e：某個模型失敗也要繼續量下一個

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
BASE=/work/mikume/amd-r9700
source "$BASE/venv/bin/activate"
export PATH="/opt/rocm/bin:$PATH"
export ROCM_PATH=/opt/rocm
unset CUDA_HOME
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$BASE/cache TMPDIR=$BASE/tmp
export TRITON_CACHE_DIR=$BASE/triton-cache VLLM_CACHE_ROOT=$BASE/vllm-cache
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export VLLM_USE_V1=1 VLLM_USE_V2_MODEL_RUNNER=0
SMI_PATH=$VIRTUAL_ENV/lib/python3.14/site-packages/_rocm_sdk_core/share/amd_smi
if [ -d "$SMI_PATH" ]; then export PYTHONPATH="${SMI_PATH}${PYTHONPATH:+:$PYTHONPATH}"; fi

python - << "PY"
import sys, torch
n = torch.cuda.device_count()
print("device_count", n)
if n != 1:
    sys.exit(f"需要剛好 1 張 GPU，現在是 {n}")
name = torch.cuda.get_device_name(0)
print("device_name", name)
if "9700" not in name:
    sys.exit("不是 R9700：" + name)
print("total_mem_gb", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
PY
if [ $? -ne 0 ]; then exit 2; fi

# 簡稱 模型；跟 #8 同一組，結果才能對照
MODELS="0.5B:Qwen/Qwen2.5-0.5B-Instruct
1.5B:Qwen/Qwen2.5-1.5B-Instruct
3B:Qwen/Qwen2.5-3B-Instruct
7B:Qwen/Qwen2.5-7B-Instruct"

any_failed=0
for entry in $MODELS; do
  name=${entry%%:*} model=${entry#*:}
  echo "[$(date +%T)] 開始 $name（$model）"
  if ! python3 experiments/amd-wake-latency/measure.py --model "$model" --name "$name" --out "$RESULT_DIR"; then
    echo "[$(date +%T)] $name 失敗，見 $RESULT_DIR/server_${name}_*.log"
    any_failed=1
  fi
done
exit $any_failed
