#!/bin/bash
# 外面調低 KV cache 上限，模型會自己交出記憶體嗎（issue #175）。
# 同一張 RTX 5090 開兩個 Qwen2.5-1.5B（A、B，kvcached 開啟），兩邊同時持續有負載、互相搶記憶體。
# 負載開始後第 LIMIT_AT 秒：limit 組用 `kvctl limit` 把 A 的上限壓到當下用量的一半；
# control 組（對照組）只記下「會壓到多少」，不動上限。兩組各 3 輪、順序交錯。
# 每輪：閒置 20 秒 → A、B 同時負載 DURATION 秒（等全部請求做完）→ 閒置 20 秒。
# 要看的是：A 多久降到新上限、B 多借到多少、A 和 B 的 TTFT/TPOT 在調上限前後怎麼變。
# limit 組有請求失敗或模型掛掉是要觀察的結果，記在 died_*.txt；control 組不該出事，出事就算實驗失敗。
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-kvctl-limit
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
EXP=experiments/kvctl-limit
SAMPLER=experiments/release-share/sample_share.py  # 每 0.5 秒記 A、B 的 kvcached 用量，沿用 release-share

MODEL=Qwen/Qwen2.5-1.5B-Instruct
RATE=${RATE:-6}            # 每個模型每秒幾個請求
DURATION=${DURATION:-180}  # 送請求的秒數
LIMIT_AT=${LIMIT_AT:-90}   # 負載開始後第幾秒調上限
TRACE_ARGS=${TRACE_ARGS:-}  # 額外傳給 gen_trace.py 的參數（kvctl-limit-drop 用來讓 A 中途降載）
PORT_A=$((20000 + SLURM_JOB_ID % 10000 * 2))
PORT_B=$((PORT_A + 1))
any_failed=0

# 流量檔約 25 MB，放節點暫存區、不進結果（亂數種子固定，gen_trace.py 隨時能重新產生一樣的檔案）
TRACE=$(mktemp --suffix=.jsonl)
trap 'rm -f "$TRACE"' EXIT
python3 "$EXP/gen_trace.py" "$TRACE" --rate "$RATE" --duration "$DURATION" $TRACE_ARGS | tee "$RESULT_DIR/trace.txt" || exit 1
echo "RATE=$RATE DURATION=$DURATION LIMIT_AT=$LIMIT_AT TRACE_ARGS=$TRACE_ARGS MODEL=$MODEL" > "$RESULT_DIR/settings.txt"

mark() { echo "$(date +%s.%N) $2" >> "$1/phases.txt"; }

start_server() {  # $1 輸出資料夾 $2 代號 $3 port $4 IPC 名稱；成功時印出 PID
  KVCACHED_IPC_NAME="$4" vllm serve "$MODEL" --port "$3" --max-model-len 4096 \
    > "$1/server_$2.log" 2>&1 &
  local pid=$!
  for _ in $(seq 300); do
    curl -sf "localhost:$3/health" >/dev/null && { echo "$pid"; return 0; }
    kill -0 "$pid" 2>/dev/null || return 1
    sleep 2
  done
  kill "$pid" 2>/dev/null; return 1
}

stop() {  # 結束程式並等它真的退出（server 是在子 shell 裡啟動的，不能用 wait），最多等 60 秒
  kill -TERM "$@" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$@" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "$@" 2>/dev/null
}

run_round() {  # $1 設定 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" server_a server_b sampler loader apply=""
  mkdir -p "$out"
  local ipc_a="kvc_${SLURM_JOB_ID}_$1_$2_A" ipc_b="kvc_${SLURM_JOB_ID}_$1_$2_B"
  [ "$1" = limit ] && apply=--apply

  if ! server_a=$(start_server "$out" A "$PORT_A" "$ipc_a"); then
    echo "[$(date +%T)] $1 第 $2 輪：A 啟動失敗，見 $out/server_A.log"; any_failed=1; return
  fi
  if ! server_b=$(start_server "$out" B "$PORT_B" "$ipc_b"); then
    echo "[$(date +%T)] $1 第 $2 輪：B 啟動失敗，見 $out/server_B.log"; any_failed=1
    stop "$server_a"; return
  fi
  cat > "$out/endpoints.json" <<EOF
{"models": [{"name": "A", "url": "http://localhost:$PORT_A", "served_model": "$MODEL"},
            {"name": "B", "url": "http://localhost:$PORT_B", "served_model": "$MODEL"}]}
EOF

  python3 "$SAMPLER" "$out" --ipc-a "$ipc_a" --ipc-b "$ipc_b" &
  sampler=$!

  mark "$out" idle1; sleep 20
  mark "$out" load
  python3 -m replay --trace "$TRACE" --endpoints "$out/endpoints.json" --out-dir "$out/replay" \
    --ignore-eos --max-inflight 4096 --timeout-s 600 > "$out/replay.log" 2>&1 &
  loader=$!
  sleep "$LIMIT_AT"
  mark "$out" limit
  python3 "$EXP/set_limit.py" --ipc "$ipc_a" --out "$out/limit.jsonl" $apply >> "$out/limit.log" 2>&1
  wait "$loader"  # 請求失敗不在這裡判斷，由 summarize.py 統計、check.py 依設定決定算不算失敗
  mark "$out" idle2; sleep 20
  mark "$out" end

  for who in A B; do
    local pid=$server_a; [ "$who" = B ] && pid=$server_b
    kill -0 "$pid" 2>/dev/null || echo "[$(date +%T)] $1 第 $2 輪：$who 中途掛掉" | tee -a "$out/died_$who.txt"
  done
  kill "$sampler" 2>/dev/null
  stop "$server_a"; stop "$server_b"
  echo "[$(date +%T)] $1 第 $2 輪完成"
  sleep 10  # 等 GPU 記憶體釋放乾淨再開下一輪
}

ORDERS=("control limit" "limit control" "control limit")
for round in 1 2 3; do
  for arm in ${ORDERS[$((round - 1))]}; do
    run_round "$arm" "$round"
  done
done

python3 "$EXP/summarize.py" "$RESULT_DIR" "$TRACE" || any_failed=1
python3 "$EXP/plot.py" "$RESULT_DIR" || any_failed=1
exit $any_failed
