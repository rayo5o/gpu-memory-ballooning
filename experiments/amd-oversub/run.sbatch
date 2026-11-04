#!/bin/bash
# 在 4 張 R9700 上重跑 #100 的超賣實驗（issue #115）。#114 還沒完成，不含搬卡。
# 16 個模型（traces/real-8gpu.jsonl），每張卡 2 個 7B + 2 個 3B。四種做法同 #100：
#   fixed  固定切分（對照組），每張卡只放 1 個 7B + 1 個 3B，沒放上卡的請求直接算失敗
#   naive  單純隨用隨借
#   paper  論文排程
#   author 作者程式的排程
# 每種 1、2、4、8 倍速各 3 輪，TTFT 目標 2 秒。輸出一律寫到 $RESULT_DIR。
# 環境沿用 #18 的 ROCm vLLM 0.27。共用的 CUDA 環境在這張卡上不能用。
#SBATCH --job-name=vt-amd-oversub
#SBATCH --partition=amd
#SBATCH --account=compute
#SBATCH --gres=gpu:amd:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=12:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"
BASE=/work/mikume/amd-r9700
source "$BASE/venv/bin/activate"
export PATH="/opt/rocm/bin:$PATH"
export ROCM_PATH=/opt/rocm
export USE_ROCM=1
unset CUDA_HOME
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$BASE/cache TMPDIR=$BASE/tmp
export TRITON_CACHE_DIR=$BASE/triton-cache VLLM_CACHE_ROOT=$BASE/vllm-cache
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

EXP=experiments/amd-oversub
SCALES="1 0.5 0.25 0.125"  # 1、2、4、8 倍速，由輕到重
TTFT_SLO_S=2
# 記憶體預算沿用 #100：每個模型算「權重 + 0.5 GiB」、每卡上限 22 GiB。R9700 整張卡 31.86 GiB，跟 5090 接近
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

run_round() {  # $1 做法 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" cfg=models.yaml launcher router="" mem scale endpoints
  [ "$1" = fixed ] && cfg=fixed.yaml
  mkdir -p "$out"
  sed -e "s/gpu: \([0-3]\),/gpu: G\1,/" -e "s/gpu: G0,/gpu: $GPU_0,/" -e "s/gpu: G1,/gpu: $GPU_1,/" \
      -e "s/gpu: G2,/gpu: $GPU_2,/" -e "s/gpu: G3,/gpu: $GPU_3,/" "$EXP/$cfg" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 第 $2 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  if [ "$1" = fixed ]; then
    endpoints="$out/endpoints-replay.json"
    python3 -c "
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
have = {m['name'] for m in d['models']}
want = {json.loads(line)['model'] for line in open(sys.argv[2], encoding='utf-8')}
d['models'] += [{'name': n, 'url': 'http://127.0.0.1:1', 'not_deployed': True} for n in sorted(want - have)]
json.dump(d, open(sys.argv[3], 'w', encoding='utf-8'), indent=2)
" "$out/endpoints.json" "$RESULT_DIR/trace.jsonl" "$endpoints"
  else
    mkdir -p "$out/router"
    python3 -m router --endpoints "$out/endpoints.json" --policy "$1" --ttft-slo-s "$TTFT_SLO_S" \
      --usable-gib "$USABLE_GIB" --overhead-gib "$OVERHEAD_GIB" \
      --port "$ROUTER_PORT" --out-dir "$out/router" > "$out/router.log" 2>&1 &
    router=$!
    for _ in $(seq 60); do [ -f "$out/router/endpoints.json" ] && break; sleep 0.5; done
    if [ ! -f "$out/router/endpoints.json" ]; then
      echo "[$(date +%T)] $1 第 $2 輪 router 沒有啟動，見 router.log"; any_failed=1
      kill "$router" 2>/dev/null; kill -TERM "$launcher"; wait "$launcher"; return
    fi
    endpoints="$out/router/endpoints.json"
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
    python3 -m replay --trace "$RESULT_DIR/trace.jsonl" --endpoints "$endpoints" \
      --out-dir "$out/scale-$scale" --time-scale "$scale" --ignore-eos --max-inflight 1024 --timeout-s 300 \
      > "$out/replay-$scale.log" 2>&1
    [ $? -ge 2 ] && { echo "[$(date +%T)] $1 第 $2 輪 $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $1 第 $2 輪，時間乘數 $scale：重播結束"
    sleep 30
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  if [ -n "$router" ]; then
    kill -0 "$router" 2>/dev/null || { echo "[$(date +%T)] $1 第 $2 輪 router 中途結束，見 router.log"; any_failed=1; }
    kill "$router" 2>/dev/null; wait "$router" 2>/dev/null
  fi
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10
}

ORDERS=("fixed naive paper author" "author paper naive fixed" "paper fixed author naive")
for round in 1 2 3; do
  for mode in ${ORDERS[$((round - 1))]}; do
    run_round "$mode" "$round"
  done
done

python3 experiments/main-baseline/summarize.py "$RESULT_DIR" || any_failed=1
exit $any_failed
