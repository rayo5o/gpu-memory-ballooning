#!/bin/bash
# 調查壓測後記憶體歸還很慢的原因（issue #9）：一張卡開一個模型，閒置 → 壓測 → 閒置 5 分鐘，
# 每 0.5 秒同時記 nvidia-smi 的總用量和 kvcached 自己回報的用量，兩者相減就是 kvcached 管不到的部分（權重、PyTorch 留著的空間）。
# 三種設定各跑 3 輪、順序交錯：default（預設，對照組）、noprealloc（關掉預先配置的備用頁）、nocache（不保留用完的快取區塊）。
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-mem-release
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1

EXP=experiments/memory-release
MODEL=Qwen/Qwen2.5-1.5B-Instruct
PORT=$((20000 + SLURM_JOB_ID % 10000 * 2))
IDLE_BEFORE=30   # 壓測前閒置幾秒，量「沒負載時」的基準
IDLE_AFTER=300   # 壓測後閒置幾秒，看記憶體還回去多少
any_failed=0

arm_env() {  # 印出某種設定要加的環境變數
  case "$1" in
    default)    echo "" ;;
    noprealloc) echo "KVCACHED_PAGE_PREALLOC_ENABLED=false KVCACHED_MIN_RESERVED_PAGES=0 KVCACHED_MAX_RESERVED_PAGES=0" ;;
    nocache)    echo "KVCACHED_MAX_CACHED_TOKENS=0" ;;
  esac
}

run_round() {  # $1 設定 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" server sampler ok=0
  mkdir -p "$out"
  local ipc="kvc_${SLURM_JOB_ID}_$1_$2"
  echo "設定 $1：$(arm_env "$1")" > "$out/env.txt"

  env $(arm_env "$1") KVCACHED_IPC_NAME="$ipc" \
    vllm serve "$MODEL" --port "$PORT" --max-model-len 4096 > "$out/server.log" 2>&1 &
  server=$!
  for _ in $(seq 300); do
    curl -sf "localhost:$PORT/health" >/dev/null && { ok=1; break; }
    kill -0 "$server" 2>/dev/null || break
    sleep 2
  done
  if [ $ok -ne 1 ]; then
    echo "[$(date +%T)] $1 第 $2 輪啟動失敗，見 $out/server.log"; any_failed=1
    kill "$server" 2>/dev/null; wait "$server" 2>/dev/null; return
  fi

  python3 "$EXP/sample.py" "$out/mem.csv" --ipc "$ipc" &
  sampler=$!

  echo "$(date +%s.%N) idle_before" >> "$out/phases.txt"; sleep "$IDLE_BEFORE"
  echo "$(date +%s.%N) burst" >> "$out/phases.txt"
  vllm bench serve --backend vllm --model "$MODEL" --port "$PORT" \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts 400 --request-rate 40 \
    --save-result --result-dir "$out" --result-filename burst.json > "$out/burst.log" 2>&1 || any_failed=1
  echo "$(date +%s.%N) idle_after" >> "$out/phases.txt"; sleep "$IDLE_AFTER"
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill -0 "$server" 2>/dev/null || { echo "[$(date +%T)] $1 第 $2 輪：模型中途掛掉" | tee -a "$out/died.txt"; any_failed=1; }
  kill "$sampler" 2>/dev/null
  kill -TERM "$server"; wait "$server" 2>/dev/null
  echo "[$(date +%T)] $1 第 $2 輪完成"
  sleep 10  # 等 GPU 記憶體釋放乾淨再開下一輪
}

# 三種設定輪流換順序，避免「後跑的那種剛好遇到機器比較忙」造成偏差
ORDERS=("default noprealloc nocache" "noprealloc nocache default" "nocache default noprealloc")
for round in 1 2 3; do
  for arm in ${ORDERS[$((round - 1))]}; do
    run_round "$arm" "$round"
  done
done

python3 "$EXP/summarize.py" "$RESULT_DIR" || any_failed=1
exit $any_failed
