#!/bin/bash
# 冒煙測試（從範本複製，驗證自動執行流程）：在同一張卡上開兩個模型（kvcached 開啟），依序壓測，記錄每個程式的 GPU 記憶體。
# 用來確認 GPU4 自動執行程式能送 job、收結果。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1
export KVCACHED_IPC_NAME=kvc_${SLURM_JOB_ID}

MODEL_A=Qwen/Qwen2.5-0.5B-Instruct
MODEL_B=Qwen/Qwen2.5-1.5B-Instruct
# port 依 job 編號錯開，避免同一台機器上的其他 job 撞到
PORT_A=$((20000 + SLURM_JOB_ID % 10000 * 2))
PORT_B=$((PORT_A + 1))

mark() { echo "$(date +%s.%N) $1" >> "$RESULT_DIR/phases.txt"; echo "[$(date +%T)] $1"; }

# 每 0.5 秒記一次各程式的 GPU 記憶體（MiB）
( while true; do
    t=$(date +%s.%N)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
    sleep 0.5
  done ) > "$RESULT_DIR/mem.csv" &
MEM_PID=$!

start_server() {  # $1 模型 $2 port $3 名稱
  vllm serve "$1" --port "$2" --no-enable-prefix-caching --max-model-len 4096 \
    > "$RESULT_DIR/server_$3.log" 2>&1 &
  local pid=$!
  for _ in $(seq 300); do
    curl -sf "localhost:$2/health" >/dev/null && { echo "$pid"; return 0; }
    kill -0 "$pid" 2>/dev/null || { echo "模型 $3 啟動失敗，見 server_$3.log" >&2; return 1; }
    sleep 2
  done
  echo "模型 $3 10 分鐘內沒啟動完成" >&2; return 1
}

bench() {  # $1 模型 $2 port $3 結果名稱
  vllm bench serve --backend vllm --model "$1" --port "$2" \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts 400 --request-rate 40 \
    --save-result --result-dir "$RESULT_DIR" --result-filename "$3.json" > "$RESULT_DIR/$3.log" 2>&1
}

SERVER_A=$(start_server "$MODEL_A" "$PORT_A" A)
SERVER_B=$(start_server "$MODEL_B" "$PORT_B" B)
trap 'kill $SERVER_A $SERVER_B $MEM_PID 2>/dev/null || true' EXIT

mark idle1;  sleep 20
mark burstA; bench "$MODEL_A" "$PORT_A" burstA
mark idle2;  sleep 20
mark burstB; bench "$MODEL_B" "$PORT_B" burstB
mark idle3;  sleep 20
mark both
bench "$MODEL_A" "$PORT_A" bothA & BENCH_A=$!
bench "$MODEL_B" "$PORT_B" bothB & BENCH_B=$!
# 只等兩個壓測。不帶參數的 wait 會連伺服器一起等，永遠不會結束
wait "$BENCH_A" "$BENCH_B"
mark idle4;  sleep 20
mark end
