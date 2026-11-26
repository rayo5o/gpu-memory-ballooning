#!/bin/bash
# 喚醒前看實際記憶體、閒置還快取，預算調回 22 GiB 重跑（issue #173）。
# 設定跟 #164 oversub-heat 相同：4 張 RTX 5090、16 個模型（每卡 2 個 7B + 2 個 3B）、traces/real-8gpu.jsonl、
# 1、2、4、8 倍速、TTFT 目標 2 秒、--reject-after-s 10（等超過 10 秒就回 503），只差在：
#   1. 每卡預算從 20 GiB 調回 22 GiB（#114、#146 用的值；#156 用它時爆記憶體）
#   2. router 加 --wake-margin-gib 2：叫醒前卡上實際要剩「權重 + 2 GiB」，不夠先叫同卡模型還快取，還不夠就延後再試
#      （2 GiB：#172 量到醒著的模型比權重多 1.2 到 1.4 GiB，再留一點給 KV cache 長大）
#   3. router 加 --idle-release-s 30：醒著的模型閒置 30 秒就叫它還快取（#78 用的門檻）
# 模型要多帶 --worker-extension-cls mem_ext.MemExt（models.yaml），router 才叫得到 release。
# 設定：naive（單純隨用隨借）與 heat_t50（照熱度讓位，門檻 50%），各跑 3 輪。對照組不在這個 job 裡：
# #146 的 naive（22 GiB，沒有這兩項）、#156（22 GiB heat，爆記憶體）、#164（20 GiB 的 naive 與 heat）。
# 結果資料夾命名 <設定>-<輪>，例如 heat_t50-2、naive-1。輸出一律寫到 $RESULT_DIR。
#SBATCH --job-name=vt-oversub-release
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=04:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up、/collective_rpc
export PYTHONPATH="$PWD/experiments/release-idle${PYTHONPATH:+:$PYTHONPATH}"  # 讓 vLLM 找得到 mem_ext.py

EXP=experiments/oversub-release
BASE=experiments/oversub-migrate  # 整理程式的出處
SCALES="1 0.5 0.25 0.125"  # 1、2、4、8 倍速，由輕到重
TTFT_SLO_S=2
REJECT_AFTER_S=10
USABLE_GIB=22
OVERHEAD_GIB=0.5
WAKE_MARGIN_GIB=2
IDLE_RELEASE_S=30
ROUTER_PORT=$((30000 + SLURM_JOB_ID % 1000))
any_failed=0

python3 -c "
import json, sys
with open(sys.argv[1], encoding='utf-8') as src, open(sys.argv[2], 'w', encoding='utf-8') as dst:
    for line in src:
        row = json.loads(line); row['ttft_slo_s'] = float(sys.argv[3])
        dst.write(json.dumps(row, ensure_ascii=False) + '\n')
" traces/real-8gpu.jsonl "$RESULT_DIR/trace.jsonl" "$TTFT_SLO_S"

IFS=, read -r GPU_0 GPU_1 GPU_2 GPU_3 _ <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

run_round() {  # $1 設定（heat_t<門檻的百分比> 或 naive） $2 第幾輪
  local out="$RESULT_DIR/$1-$2" where="$1 第 $2 輪" launcher router mem scale policy=(--policy naive)
  [[ $1 == heat_t* ]] && policy=(--policy heat --heat-threshold "$(python3 -c "print(${1#heat_t} / 100)")")
  mkdir -p "$out"
  # 先換成記號再換成實際的卡，避免 gpu: 0 換成 2 之後又被當成 2 再換一次
  sed -e "s/gpu: \([0-3]\),/gpu: G\1,/" -e "s/gpu: G0,/gpu: $GPU_0,/" -e "s/gpu: G1,/gpu: $GPU_1,/" \
      -e "s/gpu: G2,/gpu: $GPU_2,/" -e "s/gpu: G3,/gpu: $GPU_3,/" "$EXP/models.yaml" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] ${where}啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  mkdir -p "$out/router"
  python3 -m router --endpoints "$out/endpoints.json" "${policy[@]}" \
    --ttft-slo-s "$TTFT_SLO_S" --reject-after-s "$REJECT_AFTER_S" \
    --usable-gib "$USABLE_GIB" --overhead-gib "$OVERHEAD_GIB" \
    --wake-margin-gib "$WAKE_MARGIN_GIB" --idle-release-s "$IDLE_RELEASE_S" \
    --port "$ROUTER_PORT" --out-dir "$out/router" > "$out/router.log" 2>&1 &
  router=$!
  for _ in $(seq 60); do [ -f "$out/router/endpoints.json" ] && break; sleep 0.5; done
  if [ ! -f "$out/router/endpoints.json" ]; then
    echo "[$(date +%T)] $where router 沒有啟動，見 router.log"; any_failed=1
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
    [ $? -ge 2 ] && { echo "[$(date +%T)] $where $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $where，時間乘數 $scale：重播結束"
    sleep 30
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  kill -0 "$router" 2>/dev/null || { echo "[$(date +%T)] $where router 中途結束，見 router.log"; any_failed=1; }
  kill "$router" 2>/dev/null; wait "$router" 2>/dev/null
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10
}

# 每輪換一個順序，避免某種設定總是排在機器剛開機或跑很久之後
ORDERS=("naive heat_t50" "heat_t50 naive" "naive heat_t50")
# RUNS 只跑指定的「設定:第幾輪」（例如 "heat_t50:3 naive:3"），給補跑中斷的輪次用
if [ -z "${RUNS:-}" ]; then
  RUNS=""
  for round in 1 2 3; do
    for mode in ${ORDERS[$((round - 1))]}; do RUNS+="$mode:$round "; done
  done
fi
echo $RUNS > "$RESULT_DIR/runs.txt"  # check.py 照這份檢查
for run in $RUNS; do
  run_round "${run%%:*}" "${run##*:}"
done

# 跟 #114、#164 同一支整理程式，才能直接比
python3 "$BASE/summarize.py" "$RESULT_DIR" || any_failed=1
exit $any_failed
