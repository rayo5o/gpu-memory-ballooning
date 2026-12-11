#!/bin/bash
# 在 kvcached 上游 main 重跑 release-idle（#78）：0.1.6 上「壓測後 PyTorch 快取多留約 14 GiB、不叫就不還，
# 閒置時呼叫 empty_cache 就還回來」這件事，換成 main 是否仍成立。結果用來佐證要回報給上游的 issue。
# 除了 kvcached 換成 main（固定 commit，見 KVC_COMMIT），其餘跟 experiments/release-idle 完全相同，
# 腳本（mem_ext.py、idle_release.py、summarize.py、plot.py）也直接用那邊的，對照組是 0.1.6 的 results/20261031-1616-release-idle-81/。
# 兩種設定各 3 輪、順序交錯：control（只記錄，對照組）、release（閒置 30 秒自動還）。
# 每輪：閒置 30 秒 → 第一波壓測 → 閒置 120 秒（第 30 秒左右觸發還記憶體）→ 第二波壓測 → 閒置 60 秒。
# kvcached main 用 env/install-kvcached-main.sh 編譯到 /work/ray/kvc-main/<commit>，不動共用 venv；
# PYTHONPATH 排在前面，共用 venv 的 kvcached_autopatch.pth 就會載入 main。
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-release-idle-main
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
EXP=experiments/release-idle  # 共用 release-idle 的腳本
KVC_COMMIT=6e6fd07dc11f439b867d9715d85c02e50db80250  # kvcached main，2026-12-11
bash env/install-kvcached-main.sh "$KVC_COMMIT" || { echo "kvcached main 安裝失敗" >&2; exit 1; }  # 已裝好會直接結束
KVC_DIR=/work/ray/kvc-main/$KVC_COMMIT
export PYTHONPATH="$KVC_DIR:$PWD/$EXP${PYTHONPATH:+:$PYTHONPATH}"  # main 排最前面；mem_ext.py 在 $EXP
# 記下實際載入的 kvcached，check.py 會確認是 main 不是 0.1.6
mkdir -p "$RESULT_DIR"
python3 -c 'import kvcached, vllm, torch; print(kvcached.__file__); print("vllm", vllm.__version__, "torch", torch.__version__)'   > "$RESULT_DIR/kvcached.txt" 2>&1
cat "$KVC_DIR/KVCACHED_COMMIT" >> "$RESULT_DIR/kvcached.txt"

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
