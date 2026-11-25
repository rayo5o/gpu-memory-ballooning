#!/bin/bash
# 不休眠也能把 PyTorch 留著的記憶體還回去嗎（issue #78）。
# #9 發現壓測後多佔的約 14 GB 不在 kvcached 手上，懷疑是 PyTorch 快取配置器留著不還。
# 這裡用 vLLM 的 worker 擴充（mem_ext.py）直接問 PyTorch 留了多少，並在閒置時叫它還回去：
#   第 1 階段：release 之後 nvidia-smi 總用量降多少、PyTorch 回報的量能不能解釋那 14 GB
#   第 2 階段：還回去之後第二波壓測要重新借，延遲變多少
# 兩種設定各 3 輪、順序交錯：control（只記錄，對照組）、release（閒置 30 秒自動還）。
# 每輪：閒置 30 秒 → 第一波壓測 → 閒置 120 秒（第 30 秒左右觸發還記憶體）→ 第二波壓測 → 閒置 60 秒。
# 壓測強度預設每秒 40 個；設 RATES="10 80" 可一次跑多種強度（見 experiments/release-load），資料夾名稱會加上 -r<強度>。
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-release-idle
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1
export VLLM_SERVER_DEV_MODE=1  # 開啟 /collective_rpc
EXP=experiments/release-idle
export PYTHONPATH="$PWD/$EXP${PYTHONPATH:+:$PYTHONPATH}"  # 讓 vLLM 找得到 mem_ext.py

MODEL=Qwen/Qwen2.5-1.5B-Instruct
PORT=$((20000 + SLURM_JOB_ID % 10000 * 2))
IDLE_BEFORE=30
IDLE_MID=120     # 兩波壓測之間；閒置 30 秒時觸發還記憶體，之後還有約 90 秒看效果
IDLE_AFTER=60
IDLE_TRIGGER=30
RATES=${RATES:-40}
any_failed=0

snap() {  # $1 輸出資料夾 $2 時間點名稱：記一筆 PyTorch 自己回報的用量
  local r
  r=$(curl -sf -X POST "localhost:$PORT/collective_rpc" -H 'Content-Type: application/json' \
      -d '{"method": "mem_stats"}') || r='{"error": "mem_stats 呼叫失敗"}'
  echo "{\"t\": $(date +%s.%N), \"name\": \"$2\", \"result\": $r}" >> "$1/torch.jsonl"
}

bench() {  # $1 輸出資料夾 $2 結果名稱
  vllm bench serve --backend vllm --model "$MODEL" --port "$PORT" \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts 400 --request-rate "$RATE" \
    --save-result --result-dir "$1" --result-filename "$2.json" > "$1/$2.log" 2>&1 || any_failed=1
}

run_round() {  # $1 設定 $2 第幾輪；壓測強度用全域的 RATE
  local out="$RESULT_DIR/$1-$2" server sampler watcher ok=0 mode
  [ "$RATES" = 40 ] || out="$RESULT_DIR/$1-r$RATE-$2"
  mkdir -p "$out"
  local ipc="kvc_${SLURM_JOB_ID}_$1_$2"
  [ "$1" = release ] && mode=release || mode=observe

  KVCACHED_IPC_NAME="$ipc" vllm serve "$MODEL" --port "$PORT" --max-model-len 4096 \
    --worker-extension-cls mem_ext.MemExt > "$out/server.log" 2>&1 &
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

  python3 experiments/memory-release/sample.py "$out/mem.csv" --ipc "$ipc" &
  sampler=$!
  python3 "$EXP/idle_release.py" --port "$PORT" --idle "$IDLE_TRIGGER" --mode "$mode" --out "$out/release.jsonl" &
  watcher=$!

  echo "$(date +%s.%N) idle_before" >> "$out/phases.txt"; sleep "$IDLE_BEFORE"
  snap "$out" base
  echo "$(date +%s.%N) burst1" >> "$out/phases.txt"; bench "$out" burst1
  echo "$(date +%s.%N) idle_mid" >> "$out/phases.txt"; sleep "$IDLE_MID"
  snap "$out" before_burst2
  echo "$(date +%s.%N) burst2" >> "$out/phases.txt"; bench "$out" burst2
  echo "$(date +%s.%N) idle_after" >> "$out/phases.txt"; sleep "$IDLE_AFTER"
  snap "$out" end
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill -0 "$server" 2>/dev/null || { echo "[$(date +%T)] $1 第 $2 輪：模型中途掛掉" | tee -a "$out/died.txt"; any_failed=1; }
  kill "$sampler" "$watcher" 2>/dev/null
  kill -TERM "$server"; wait "$server" 2>/dev/null
  echo "[$(date +%T)] $1 第 $2 輪完成"
  sleep 10  # 等 GPU 記憶體釋放乾淨再開下一輪
}

ORDERS=("control release" "release control" "control release")
for RATE in $RATES; do
  for round in 1 2 3; do
    for arm in ${ORDERS[$((round - 1))]}; do
      run_round "$arm" "$round"
    done
  done
done

python3 "$EXP/summarize.py" "$RESULT_DIR" || any_failed=1
python3 "$EXP/plot.py" "$RESULT_DIR" || any_failed=1  # 畫不出圖就算失敗，matplotlib 已裝進共用環境（env/requirements.lock）
exit $any_failed
