#!/bin/bash
# 主實驗第二階段（issue #16）：跟 main-baseline 同樣 8 個模型擠在 2 張卡、同一份流量與倍速，
# 但請求先經過 router，比較「論文的排程」（paper）與「作者公開程式的做法」（author）。兩者都開 kvcached 與休眠模式。
# 每輪開一次模型與 router，依序用 2、4、8、16 倍速重播；TTFT 目標 2 秒。兩種做法交錯各跑 3 輪。輸出一律寫到 $RESULT_DIR。
#SBATCH --job-name=vt-main-router
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:30:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up

EXP=experiments/main-router
SCALES="0.5 0.25 0.125 0.0625"  # 跟 main-baseline 相同：2、4、8、16 倍速
TTFT_SLO_S=2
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

run_round() {  # $1 做法 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" launcher router mem scale
  mkdir -p "$out/router"
  sed -e "s/gpu: 0,/gpu: $GPU_A,/" -e "s/gpu: 1,/gpu: $GPU_B,/" "$EXP/models.yaml" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 第 $2 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  python3 -m router --endpoints "$out/endpoints.json" --policy "$1" --ttft-slo-s "$TTFT_SLO_S" \
    --port "$ROUTER_PORT" --out-dir "$out/router" > "$out/router.log" 2>&1 &
  router=$!
  for _ in $(seq 60); do [ -f "$out/router/endpoints.json" ] && break; sleep 0.5; done
  if [ ! -f "$out/router/endpoints.json" ]; then
    echo "[$(date +%T)] $1 第 $2 輪 router 沒有啟動，見 router.log"; any_failed=1
    kill "$router" 2>/dev/null; kill -TERM "$launcher"; wait "$launcher"; return
  fi

  ( while true; do
      t=$(date +%s.%N)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
      sleep 0.5
    done ) > "$out/mem.csv" &
  mem=$!

  for scale in $SCALES; do
    echo "$(date +%s.%N) scale$scale" >> "$out/phases.txt"
    python3 -m replay --trace "$RESULT_DIR/trace.jsonl" --endpoints "$out/router/endpoints.json" \
      --out-dir "$out/scale-$scale" --time-scale "$scale" --ignore-eos --max-inflight 1024 --timeout-s 300 \
      > "$out/replay-$scale.log" 2>&1
    [ $? -ge 2 ] && { echo "[$(date +%T)] $1 第 $2 輪 $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $1 第 $2 輪，時間乘數 $scale：重播結束"
    sleep 30
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  if ! kill -0 "$router" 2>/dev/null; then
    echo "[$(date +%T)] $1 第 $2 輪 router 中途結束，見 router.log"; any_failed=1
  fi
  kill "$router" 2>/dev/null; wait "$router" 2>/dev/null
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10
}

for round in 1 2 3; do
  if [ $((round % 2)) -eq 1 ]; then policies="paper author"; else policies="author paper"; fi
  for policy in $policies; do
    run_round "$policy" "$round"
  done
done

python3 experiments/main-baseline/summarize.py "$RESULT_DIR" || any_failed=1
exit $any_failed
