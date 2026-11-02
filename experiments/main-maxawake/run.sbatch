#!/bin/bash
# 讓位加上時間限制（issue #112）：驗證超賣時排程沒用，是不是因為「手上有請求就不能讓位」。
# 設定跟 #100 的 main-oversub 完全相同（2 張卡、每卡 2 個 7B + 2 個 3B、traces/real-4gpu.jsonl、1、2、4、8 倍速、TTFT 目標 2 秒、
# 同樣的記憶體預算），只多給 router --max-awake-s：模型連續醒著超過 N 秒、同卡有模型在等就換人，見 router/README.md。
# naive、paper、author 三種做法 × N = 5、20 秒，各跑 3 輪；對照組直接用 #100 的結果（results/20261102-1247-main-oversub-110/）。
# 結果資料夾命名 <做法>_n<N>-<輪>，例如 paper_n5-2。輸出一律寫到 $RESULT_DIR。
#SBATCH --job-name=vt-main-maxawake
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=09:30:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up

BASE=experiments/main-oversub  # 模型設定與記憶體預算的出處，數字的由來見那裡的 run.sbatch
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
" traces/real-4gpu.jsonl "$RESULT_DIR/trace.jsonl" "$TTFT_SLO_S"

IFS=, read -r GPU_A GPU_B _ <<< "${CUDA_VISIBLE_DEVICES:-0,1}"

run_round() {  # $1 做法 $2 N（秒） $3 第幾輪
  local out="$RESULT_DIR/$1_n$2-$3" launcher router mem scale
  mkdir -p "$out"
  sed -e "s/gpu: 0,/gpu: $GPU_A,/" -e "s/gpu: 1,/gpu: $GPU_B,/" "$BASE/models.yaml" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 N=$2 第 $3 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  mkdir -p "$out/router"
  python3 -m router --endpoints "$out/endpoints.json" --policy "$1" --ttft-slo-s "$TTFT_SLO_S" \
    --usable-gib "$USABLE_GIB" --overhead-gib "$OVERHEAD_GIB" --max-awake-s "$2" \
    --port "$ROUTER_PORT" --out-dir "$out/router" > "$out/router.log" 2>&1 &
  router=$!
  for _ in $(seq 60); do [ -f "$out/router/endpoints.json" ] && break; sleep 0.5; done
  if [ ! -f "$out/router/endpoints.json" ]; then
    echo "[$(date +%T)] $1 N=$2 第 $3 輪 router 沒有啟動，見 router.log"; any_failed=1
    kill "$router" 2>/dev/null; kill -TERM "$launcher"; wait "$launcher"; return
  fi

  ( while true; do
      t=$(date +%s.%N)
      nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed "s/^/$t,gpu,/"
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
      sleep 0.5
    done ) > "$out/mem.csv" &
  mem=$!

  for scale in $SCALES; do
    echo "$(date +%s.%N) scale$scale" >> "$out/phases.txt"
    python3 -m replay --trace "$RESULT_DIR/trace.jsonl" --endpoints "$out/router/endpoints.json" \
      --out-dir "$out/scale-$scale" --time-scale "$scale" --ignore-eos --max-inflight 1024 --timeout-s 300 \
      > "$out/replay-$scale.log" 2>&1
    [ $? -ge 2 ] && { echo "[$(date +%T)] $1 N=$2 第 $3 輪 $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $1 N=$2 第 $3 輪，時間乘數 $scale：重播結束"
    sleep 30
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  kill -0 "$router" 2>/dev/null || { echo "[$(date +%T)] $1 N=$2 第 $3 輪 router 中途結束，見 router.log"; any_failed=1; }
  kill "$router" 2>/dev/null; wait "$router" 2>/dev/null
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10
}

# 每輪換一個順序，避免某種設定總是排在機器剛開機或跑很久之後
ORDERS=("naive:5 paper:5 author:5 naive:20 paper:20 author:20"
        "author:20 paper:20 naive:20 author:5 paper:5 naive:5"
        "paper:20 naive:5 author:20 paper:5 naive:20 author:5")
for round in 1 2 3; do
  for item in ${ORDERS[$((round - 1))]}; do
    run_round "${item%:*}" "${item#*:}" "$round"
  done
done

python3 experiments/main-baseline/summarize.py "$RESULT_DIR" || any_failed=1
exit $any_failed
