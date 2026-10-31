#!/bin/bash
# 主實驗第一階段（issue #16）：8 個模型擠在 2 張卡，重播 traces/real-4gpu.jsonl，比較 fixed（各固定切 16%，對照組）與 kvcached。
# 每輪開一次模型，依序用 2、4、8、16 倍速重播；TTFT 目標 2 秒。兩種模式交錯各跑 3 輪。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-main-baseline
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

EXP=experiments/main-baseline
SCALES="0.5 0.25 0.125 0.0625"  # 重播的時間乘數：2、4、8、16 倍速，由輕到重
TTFT_SLO_S=2
any_failed=0

# 流量檔加上 TTFT 目標，重播程式才會算達標比例
python3 -c "
import json, sys
with open(sys.argv[1], encoding='utf-8') as src, open(sys.argv[2], 'w', encoding='utf-8') as dst:
    for line in src:
        row = json.loads(line); row['ttft_slo_s'] = float(sys.argv[3])
        dst.write(json.dumps(row, ensure_ascii=False) + '\n')
" traces/real-4gpu.jsonl "$RESULT_DIR/trace.jsonl" "$TTFT_SLO_S"

# models.yaml 的 gpu 0、1 換成 Slurm 分到的兩張卡
IFS=, read -r GPU_A GPU_B _ <<< "${CUDA_VISIBLE_DEVICES:-0,1}"

run_round() {  # $1 模式 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" launcher mem scale
  mkdir -p "$out"
  sed -e "s/^mode: .*/mode: $1/" -e "s/gpu: 0,/gpu: $GPU_A,/" -e "s/gpu: 1,/gpu: $GPU_B,/" "$EXP/models.yaml" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 第 $2 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  # 每 0.5 秒記一次各程式的 GPU 記憶體（MiB），格式跟記憶體看板相同
  ( while true; do
      t=$(date +%s.%N)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
      sleep 0.5
    done ) > "$out/mem.csv" &
  mem=$!

  for scale in $SCALES; do
    echo "$(date +%s.%N) scale$scale" >> "$out/phases.txt"
    # 有請求沒達標或失敗時重播程式以 1 結束，那是要量的結果，不算這一輪失敗；2 以上才是設定或執行錯誤
    python3 -m replay --trace "$RESULT_DIR/trace.jsonl" --endpoints "$out/endpoints.json" \
      --out-dir "$out/scale-$scale" --time-scale "$scale" --ignore-eos --max-inflight 1024 --timeout-s 300 \
      > "$out/replay-$scale.log" 2>&1
    [ $? -ge 2 ] && { echo "[$(date +%T)] $1 第 $2 輪 $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $1 第 $2 輪，時間乘數 $scale：重播結束"
    sleep 30  # 讓上一段的請求和記憶體回收完再進下一段
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10  # 等 GPU 記憶體釋放乾淨再開下一輪
}

# 兩種模式交錯跑，避免「後跑的那種剛好遇到機器比較忙」造成偏差
for round in 1 2 3; do
  if [ $((round % 2)) -eq 1 ]; then modes="fixed kvcached"; else modes="kvcached fixed"; fi
  for mode in $modes; do
    run_round "$mode" "$round"
  done
done

python3 "$EXP/summarize.py" "$RESULT_DIR" || any_failed=1
exit $any_failed
