#!/bin/bash
# 超賣主實驗的準備（issue #100），在一張卡上做三件事：
#   1. 量 3B、7B 處理輸入（prefill）的速度，給 router 的 MODEL_TABLE 用（prefill.py，各 5 輪 × 6 種長度）
#   2. 固定切分放 1 個 7B + 2 個 3B（fixed.yaml），三個一起壓測，看會不會爆記憶體；開不起來就改試 1 個 7B + 1 個 3B
#   3. 2 個 7B + 2 個 3B 超賣（cycle.yaml），每次最多醒著 1 個 7B + 1 個 3B，輪流休眠、喚醒、壓測，看休眠是不是真的還出記憶體（cycle.py）
# 輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-oversub-prep
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:15:00
set -uo pipefail  # 不用 -e：某一段失敗也要繼續做下一段

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up

EXP=experiments/oversub-prep
GPU=${CUDA_VISIBLE_DEVICES:-0}
GPU=${GPU%%,*}
any_failed=0

# 每 0.5 秒記一次整張卡和各程式的記憶體（MiB）
( while true; do
    t=$(date +%s.%N)
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | sed "s/^/$t,total,/"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
    sleep 0.5
  done ) > "$RESULT_DIR/mem.csv" &
MEM_PID=$!
trap 'kill $MEM_PID 2>/dev/null' EXIT

mark() { echo "$(date +%s.%N) $1" >> "$RESULT_DIR/phases.txt"; echo "[$(date +%T)] $1"; }

# 啟動一組模型（背景），等 endpoints.json 出現。成功回 0，launcher 的 pid 放在 LAUNCHER
start_group() {  # $1 設定檔 $2 輸出資料夾
  mkdir -p "$2"
  sed "s/gpu: 0,/gpu: $GPU,/" "$1" > "$2/models.yaml"
  python3 launch/launch.py "$2/models.yaml" --out-dir "$2" --timeout 900 > "$2/launch.log" 2>&1 &
  LAUNCHER=$!
  while [ ! -f "$2/endpoints.json" ]; do
    kill -0 "$LAUNCHER" 2>/dev/null || return 1
    sleep 2
  done
}
stop_group() { kill -TERM "$LAUNCHER" 2>/dev/null; wait "$LAUNCHER" 2>/dev/null; sleep 10; }

# 1. prefill 速度
mark prefill
for entry in 3B:Qwen/Qwen2.5-3B-Instruct 7B:Qwen/Qwen2.5-7B-Instruct; do
  if ! python3 "$EXP/prefill.py" --model "${entry#*:}" --name "${entry%%:*}" --out "$RESULT_DIR"; then
    echo "[$(date +%T)] ${entry%%:*} prefill 量測失敗，見 server_prefill_${entry%%:*}.log"; any_failed=1
  fi
  sleep 10
done

# 2. 固定切分放不放得下：三個模型一起壓測，負載跟 cycle.py 相同
mark fixed
fixed_ok=""
for cfg in fixed fixed-two; do
  out="$RESULT_DIR/$cfg"
  if ! start_group "$EXP/$cfg.yaml" "$out"; then
    echo "[$(date +%T)] $cfg 啟動失敗：$(tail -1 "$out/launch.log")"
    wait "$LAUNCHER" 2>/dev/null; sleep 10; continue
  fi
  pids=()
  for row in $(python3 -c "import json,sys; [print(m['name']+','+m['model']+','+m['url']) for m in json.load(open(sys.argv[1]))['models']]" "$out/endpoints.json"); do
    IFS=, read -r name model url <<< "$row"
    vllm bench serve --backend vllm --base-url "$url" --model "$model" --served-model-name "$name" \
      --dataset-name random --random-input-len 512 --random-output-len 128 --ignore-eos \
      --num-prompts 200 --request-rate 8 --save-result --result-dir "$out" --result-filename "bench-$name.json" \
      > "$out/bench-$name.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  # 撐住的條件：沒有模型掛掉（掛了 launcher 會自己結束），而且每個請求都成功
  if kill -0 "$LAUNCHER" 2>/dev/null && python3 -c "
import json, sys
sys.exit(any(json.load(open(f)).get('failed', 1) or json.load(open(f)).get('completed') != 200 for f in sys.argv[1:]))
" "$out"/bench-*.json; then fixed_ok=$cfg; fi
  stop_group
  [ -n "$fixed_ok" ] && break
done
echo "${fixed_ok:-none}" > "$RESULT_DIR/fixed.txt"
[ -z "$fixed_ok" ] && { echo "[$(date +%T)] 兩種固定切分都撐不住"; any_failed=1; }

# 3. 超賣輪流休眠、喚醒
mark cycle
out="$RESULT_DIR/cycle"
if start_group "$EXP/cycle.yaml" "$out"; then
  python3 "$EXP/cycle.py" --endpoints "$out/endpoints.json" --gpu "$GPU" --out "$out" || any_failed=1
  kill -0 "$LAUNCHER" 2>/dev/null || { echo "[$(date +%T)] 超賣測試中有模型掛掉，見 cycle/launch.log"; any_failed=1; }
  stop_group
else
  echo "[$(date +%T)] 超賣那組啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1
fi
mark end
exit $any_failed
