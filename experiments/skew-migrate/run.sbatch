#!/bin/bash
# 熱門模型集中放置時的跨卡搬移（issue #176）：設定同 experiments/oversub-migrate/（#114、#146），只改初始放置。
# 16 個模型照請求量由多到少依序填卡，熱門的 7B 集中在卡 0、1（見 models.yaml），檢驗「#146 搬卡沒效果是因為每張卡一樣擠」。
# 三種做法：
#   naive    單純隨用隨借：kvcached + 休眠，請求先到先送，喚醒時空間不夠就讓位
#   paper    論文的排程 + 讓位，Algorithm 1 建議搬卡時不搬
#   migrate  同 paper，加上真的搬卡（最熱的 large-0、large-1 在冷卡 2、3 各有一份備份，見 migrate.yaml），搬移門檻 THRESHOLD
# 不跑固定切分：它跟放置無關，#146 已經有了。
# 三種都經過 router，請求到達後 REJECT_AFTER_S 秒還沒回第一個字就回 503（太忙），算未達標，另外統計拒絕比例。
# 每輪重開一次模型，依序用 1、2、4、8 倍速重播；TTFT 目標 2 秒。每種各跑 3 輪，每輪換一個順序。輸出一律寫到 $RESULT_DIR。
# 時間：#146 每組（一種做法一輪、4 種倍速）約 24 分鐘，9 組約 3.6 小時，上限給 6 小時。
#SBATCH --job-name=vt-skew-migrate
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=06:00:00
# 台灣時間 2026-11-29 05:00 才開始（GPU4 的時鐘是 UTC）：照過去 3 週別人的 job 紀錄，05:00 起 4 小時別人平均只用 1.8 張卡、
# 新送 job 的人最少（平均 4.2 人），我們佔滿 4 張卡約 3.6 小時最不會擋到人。時間過了之後再送會直接開始
#SBATCH --begin=2026-11-28T21:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up

EXP=experiments/skew-migrate
SCALES="1 0.5 0.25 0.125"  # 1、2、4、8 倍速，由輕到重
TTFT_SLO_S=2
REJECT_AFTER_S=10  # 目標的 5 倍；#100 最慢 5% 要等 16 到 112 秒，真實服務不會讓人等這麼久
# 讓位的記憶體預算沿用 #100（main-oversub/run.sbatch 有推算）：每個模型算「權重 + 0.5 GiB」、每卡上限 22 GiB，
# 7B + 3B 放得下，7B + 7B、7B + 3B + 3B 放不下。搬卡組每卡多一份睡著的備份，KV cache 能用的空間少約 2 GiB
USABLE_GIB=22
OVERHEAD_GIB=0.5
# 搬移門檻：Algorithm 1 的 KVPR 差距，新卡要比原卡低超過這個值才搬。沿用 #146 的 0.003（幾乎照建議都搬）
THRESHOLD=0.003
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

run_round() {  # $1 設定 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" cfg=models.yaml policy=$1 extra=() launcher router mem scale endpoints
  case $1 in
    migrate) cfg=migrate.yaml; policy=paper; extra=(--migration-threshold "$THRESHOLD") ;;
  esac
  extra+=(--usable-gib "$USABLE_GIB" --overhead-gib "$OVERHEAD_GIB")
  mkdir -p "$out"
  # 先換成記號再換成實際的卡，避免 gpu: 0 換成 2 之後又被當成 2 再換一次
  sed -e "s/gpu: \([0-3]\),/gpu: G\1,/" -e "s/gpu: G0,/gpu: $GPU_0,/" -e "s/gpu: G1,/gpu: $GPU_1,/" \
      -e "s/gpu: G2,/gpu: $GPU_2,/" -e "s/gpu: G3,/gpu: $GPU_3,/" "$EXP/$cfg" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 第 $2 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  mkdir -p "$out/router"
  python3 -m router --endpoints "$out/endpoints.json" --policy "$policy" --ttft-slo-s "$TTFT_SLO_S" \
    --reject-after-s "$REJECT_AFTER_S" "${extra[@]}" \
    --port "$ROUTER_PORT" --out-dir "$out/router" > "$out/router.log" 2>&1 &
  router=$!
  for _ in $(seq 60); do [ -f "$out/router/endpoints.json" ] && break; sleep 0.5; done
  if [ ! -f "$out/router/endpoints.json" ]; then
    echo "[$(date +%T)] $1 第 $2 輪 router 沒有啟動，見 router.log"; any_failed=1
    kill "$router" 2>/dev/null; kill -TERM "$launcher"; wait "$launcher"; return
  fi
  endpoints="$out/router/endpoints.json"  # 沒有固定切分，16 個模型都在 router 上

  ( while true; do
      t=$(date +%s.%N)
      nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed "s/^/$t,gpu,/"
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
      sleep 0.5
    done ) > "$out/mem.csv" &
  mem=$!

  for scale in $SCALES; do
    echo "$(date +%s.%N) scale$scale" >> "$out/phases.txt"
    python3 -m replay --trace "$RESULT_DIR/trace.jsonl" --endpoints "$endpoints" \
      --out-dir "$out/scale-$scale" --time-scale "$scale" --ignore-eos --max-inflight 1024 --timeout-s 300 \
      > "$out/replay-$scale.log" 2>&1
    [ $? -ge 2 ] && { echo "[$(date +%T)] $1 第 $2 輪 $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $1 第 $2 輪，時間乘數 $scale：重播結束"
    sleep 30
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  kill -0 "$router" 2>/dev/null || { echo "[$(date +%T)] $1 第 $2 輪 router 中途結束，見 router.log"; any_failed=1; }
  kill "$router" 2>/dev/null; wait "$router" 2>/dev/null
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10
}

# 每輪換一個順序，避免某種設定總是排在機器剛開機或跑很久之後
ORDERS=("naive paper migrate"
        "migrate paper naive"
        "paper migrate naive")
# RUNS 只跑指定的「設定:第幾輪」（例如 "paper:3 naive:3"），給補跑中斷的輪次用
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

python3 "$EXP/summarize.py" "$RESULT_DIR" || any_failed=1
exit $any_failed
