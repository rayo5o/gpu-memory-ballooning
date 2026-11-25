#!/bin/bash
# A 還出來的記憶體，B 借得到嗎（issue #78 第 3 階段）。
# 同一張 RTX 5090 開兩個 Qwen2.5-1.5B（A、B，kvcached 開啟）。先壓 A，A 壓測後會留著約 20 GB 不還；
# 再壓 B，B 單獨壓測時要漲到約 28 GB，但卡上只剩約 7 GB。
# 兩種設定各 3 輪、順序交錯：control（A 只記錄不還，對照組）、release（A 閒置 30 秒自動還，見 experiments/release-idle）。
# 每輪：閒置 30 秒 → 壓 A → 閒置 60 秒（第 30 秒觸發）→ 壓 B → 閒置 30 秒。
# control 組 B 可能因為記憶體不夠出錯或當掉，這是要觀察的結果，記在 died_B.txt，不算實驗失敗。
# mem.csv、phases.txt、server_A.log、server_B.log 的格式跟 smoke-test 一樣，可以用 dashboard/make_replay.py 回放。
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-release-share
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
EXP=experiments/release-share
SHARED=experiments/release-idle  # mem_ext.py、idle_release.py 沿用 release-idle 的
export PYTHONPATH="$PWD/$SHARED${PYTHONPATH:+:$PYTHONPATH}"

MODEL=Qwen/Qwen2.5-1.5B-Instruct
PORT_A=$((20000 + SLURM_JOB_ID % 10000 * 2))
PORT_B=$((PORT_A + 1))
any_failed=0

mark() { echo "$(date +%s.%N) $2" >> "$1/phases.txt"; }

snap() {  # $1 輸出資料夾 $2 port $3 名稱：記一筆 PyTorch 自己回報的用量
  local r
  r=$(curl -sf -X POST "localhost:$2/collective_rpc" -H 'Content-Type: application/json' \
      -d '{"method": "mem_stats"}') || r='{"error": "mem_stats 呼叫失敗"}'
  echo "{\"t\": $(date +%s.%N), \"name\": \"$3\", \"result\": $r}" >> "$1/torch.jsonl"
}

start_server() {  # $1 輸出資料夾 $2 代號 $3 port $4 IPC 名稱；成功時印出 PID
  KVCACHED_IPC_NAME="$4" vllm serve "$MODEL" --port "$3" --max-model-len 4096 \
    --worker-extension-cls mem_ext.MemExt > "$1/server_$2.log" 2>&1 &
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

bench() {  # $1 輸出資料夾 $2 port $3 結果名稱
  vllm bench serve --backend vllm --model "$MODEL" --port "$2" \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts 400 --request-rate 40 \
    --save-result --result-dir "$1" --result-filename "$3.json" > "$1/$3.log" 2>&1
}

run_round() {  # $1 設定 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" server_a server_b sampler watcher mode
  mkdir -p "$out"
  local ipc_a="kvc_${SLURM_JOB_ID}_$1_$2_A" ipc_b="kvc_${SLURM_JOB_ID}_$1_$2_B"
  [ "$1" = release ] && mode=release || mode=observe

  if ! server_a=$(start_server "$out" A "$PORT_A" "$ipc_a"); then
    echo "[$(date +%T)] $1 第 $2 輪：A 啟動失敗，見 $out/server_A.log"; any_failed=1; return
  fi
  if ! server_b=$(start_server "$out" B "$PORT_B" "$ipc_b"); then
    echo "[$(date +%T)] $1 第 $2 輪：B 啟動失敗，見 $out/server_B.log"; any_failed=1
    stop "$server_a"; return
  fi

  python3 "$EXP/sample_share.py" "$out" --ipc-a "$ipc_a" --ipc-b "$ipc_b" &
  sampler=$!
  python3 "$SHARED/idle_release.py" --port "$PORT_A" --idle 30 --mode "$mode" --out "$out/release.jsonl" &
  watcher=$!

  mark "$out" idle1; sleep 30
  mark "$out" burstA; bench "$out" "$PORT_A" burstA || any_failed=1
  mark "$out" idle2; sleep 60
  snap "$out" "$PORT_A" A_before_burstB; snap "$out" "$PORT_B" B_before_burstB
  mark "$out" burstB; bench "$out" "$PORT_B" burstB  # B 出錯是要觀察的結果，不算實驗失敗
  mark "$out" idle3; sleep 30
  mark "$out" end

  kill -0 "$server_a" 2>/dev/null || { echo "[$(date +%T)] $1 第 $2 輪：A 中途掛掉" | tee -a "$out/died.txt"; any_failed=1; }
  kill -0 "$server_b" 2>/dev/null || echo "[$(date +%T)] $1 第 $2 輪：B 中途掛掉" | tee -a "$out/died_B.txt"
  kill "$sampler" "$watcher" 2>/dev/null
  stop "$server_a"; stop "$server_b"
  echo "[$(date +%T)] $1 第 $2 輪完成"
  sleep 10  # 等 GPU 記憶體釋放乾淨再開下一輪
}

ORDERS=("control release" "release control" "control release")
for round in 1 2 3; do
  for arm in ${ORDERS[$((round - 1))]}; do
    run_round "$arm" "$round"
  done
done

python3 "$EXP/summarize.py" "$RESULT_DIR" || any_failed=1
python3 "$EXP/plot.py" "$RESULT_DIR" || any_failed=1  # 畫不出圖就算失敗，matplotlib 已裝進共用環境（env/requirements.lock）
exit $any_failed
