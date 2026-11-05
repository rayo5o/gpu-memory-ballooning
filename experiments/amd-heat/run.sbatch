#!/bin/bash
# 照熱度讓位搬到 4 張 R9700（issue #154）：#150 的 --policy heat 用 #115 amd-oversub 的設定重跑。
# 16 個模型、每卡 2 個 7B + 2 個 3B（模型設定直接用 experiments/amd-oversub/models.yaml）、traces/real-8gpu.jsonl、
# 1、2、4、8 倍速、TTFT 目標 2 秒、同樣的記憶體預算。#115 沒開拒絕，這裡也不開。
# 門檻 T = 0.2、0.5、1.0，各跑 3 輪；對照組直接用 #115 的四種做法（results/20261105-0022-amd-oversub-115/）。
# 結果資料夾命名 heat_t<T 的百分比>-<輪>，例如 heat_t50-2。輸出一律寫到 $RESULT_DIR。
# 環境沿用 #18 的 ROCm vLLM 0.27，跟 5090 的 CUDA vLLM 0.30 不同，兩種卡之間只比方向。
#SBATCH --job-name=vt-amd-heat
#SBATCH --partition=amd
#SBATCH --account=compute
#SBATCH --gres=gpu:amd:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=06:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"
ENV_DIR=/work/mikume/amd-r9700
source "$ENV_DIR/venv/bin/activate"
export PATH="/opt/rocm/bin:$PATH"
export ROCM_PATH=/opt/rocm
export USE_ROCM=1
unset CUDA_HOME
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
# 快取與暫存放送 job 的人自己的目錄：用 mikume 的目錄時，別的帳號寫不進去，vLLM 一啟動就報 hipErrorInvalidValue
# （#157 的 job 1978 每輪都這樣失敗；診斷 job 1979 同一張卡只換這四個目錄就正常啟動）
CACHE_DIR=/work/$USER/amd-cache
mkdir -p "$CACHE_DIR"/{cache,tmp,triton-cache,vllm-cache}
export XDG_CACHE_HOME=$CACHE_DIR/cache TMPDIR=$CACHE_DIR/tmp
export TRITON_CACHE_DIR=$CACHE_DIR/triton-cache VLLM_CACHE_ROOT=$CACHE_DIR/vllm-cache
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export VLLM_USE_V1=1 VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_SERVER_DEV_MODE=1
SMI_PATH=$VIRTUAL_ENV/lib/python3.14/site-packages/_rocm_sdk_core/share/amd_smi
if [ -d "$SMI_PATH" ]; then export PYTHONPATH="${SMI_PATH}${PYTHONPATH:+:$PYTHONPATH}"; fi

python - << "PY"
import sys, torch
n = torch.cuda.device_count()
print("device_count", n)
if n != 4:
    sys.exit(f"需要 4 張 GPU，現在是 {n}")
for i in range(n):
    name = torch.cuda.get_device_name(i)
    print("device", i, name)
    if "9700" not in name:
        sys.exit("不是 R9700：" + name)
PY
if [ $? -ne 0 ]; then exit 2; fi

BASE=experiments/amd-oversub  # 模型設定與記憶體預算的出處，數字的由來見那裡的 run.sbatch
SCALES="1 0.5 0.25 0.125"  # 1、2、4、8 倍速，由輕到重
TTFT_SLO_S=2
USABLE_GIB=22
OVERHEAD_GIB=0.5
ROUTER_PORT=$((30000 + SLURM_JOB_ID % 1000))
any_failed=0

python3 -c "
import json, sys
with open(sys.argv[1], encoding='utf-8') as src, open(sys.argv[2], 'w', encoding='utf-8') as dst:
    for line in src:
        row = json.loads(line); row['ttft_slo_s'] = float(sys.argv[3])
        dst.write(json.dumps(row, ensure_ascii=False) + '\n')
" traces/real-8gpu.jsonl "$RESULT_DIR/trace.jsonl" "$TTFT_SLO_S"

IFS=, read -r GPU_0 GPU_1 GPU_2 GPU_3 _ <<< "${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
if [ -z "${GPU_3:-}" ]; then
  echo "需要 4 張卡的編號，ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES-<unset>}"
  exit 2
fi

run_round() {  # $1 門檻的百分比（資料夾名稱用） $2 第幾輪
  local out="$RESULT_DIR/heat_t$1-$2" where="門檻 $1% 第 $2 輪" launcher router mem scale threshold
  threshold=$(python3 -c "print($1 / 100)")
  mkdir -p "$out"
  sed -e "s/gpu: \([0-3]\),/gpu: G\1,/" -e "s/gpu: G0,/gpu: $GPU_0,/" -e "s/gpu: G1,/gpu: $GPU_1,/" \
      -e "s/gpu: G2,/gpu: $GPU_2,/" -e "s/gpu: G3,/gpu: $GPU_3,/" "$BASE/models.yaml" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] ${where}啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  mkdir -p "$out/router"
  python3 -m router --endpoints "$out/endpoints.json" --policy heat --heat-threshold "$threshold" \
    --ttft-slo-s "$TTFT_SLO_S" --usable-gib "$USABLE_GIB" --overhead-gib "$OVERHEAD_GIB" \
    --port "$ROUTER_PORT" --out-dir "$out/router" > "$out/router.log" 2>&1 &
  router=$!
  for _ in $(seq 60); do [ -f "$out/router/endpoints.json" ] && break; sleep 0.5; done
  if [ ! -f "$out/router/endpoints.json" ]; then
    echo "[$(date +%T)] $where router 沒有啟動，見 router.log"; any_failed=1
    kill "$router" 2>/dev/null; kill -TERM "$launcher"; wait "$launcher"; return
  fi

  # 四張 R9700 是 drm card5 到 card8。nvidia-smi 在這張卡上沒有整卡用量
  ( while true; do
      printf "%s" "$(date +%s.%N)"
      for c in 5 6 7 8; do
        f=/sys/class/drm/card$c/device/mem_info_vram_used
        printf " card%s:%s" "$c" "$(cat "$f" 2>/dev/null || echo na)"
      done
      printf "\n"
      sleep 0.5
    done ) > "$out/mem.csv" &
  mem=$!

  for scale in $SCALES; do
    echo "$(date +%s.%N) scale$scale" >> "$out/phases.txt"
    python3 -m replay --trace "$RESULT_DIR/trace.jsonl" --endpoints "$out/router/endpoints.json" \
      --out-dir "$out/scale-$scale" --time-scale "$scale" --ignore-eos --max-inflight 1024 --timeout-s 300 \
      > "$out/replay-$scale.log" 2>&1
    [ $? -ge 2 ] && { echo "[$(date +%T)] $where $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $where，時間乘數 $scale：重播結束"
    sleep 30
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  kill -0 "$router" 2>/dev/null || { echo "[$(date +%T)] $where router 中途結束，見 router.log"; any_failed=1; }
  kill "$router" 2>/dev/null; wait "$router" 2>/dev/null
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10
}

# 每輪換一個順序，避免某個門檻總是排在機器剛開機或跑很久之後
ORDERS=("20 50 100" "100 20 50" "50 100 20")
# RUNS 只跑指定的「門檻:第幾輪」（例如 "20:3 50:3"），給補跑中斷的輪次用
if [ -z "${RUNS:-}" ]; then
  RUNS=""
  for round in 1 2 3; do
    for t in ${ORDERS[$((round - 1))]}; do RUNS+="$t:$round "; done
  done
fi
echo $RUNS > "$RESULT_DIR/runs.txt"  # check.py 照這份檢查
for run in $RUNS; do
  run_round "${run%%:*}" "${run##*:}"
done

python3 experiments/main-baseline/summarize.py "$RESULT_DIR" || any_failed=1
exit $any_failed
