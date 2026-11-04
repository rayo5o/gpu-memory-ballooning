#!/bin/bash
# 4 張卡的超賣實驗加真實跨卡搬移（issue #114）：#100 main-oversub 放大到 4 張卡、16 個模型，重播 traces/real-8gpu.jsonl。
# 五種設定：
#   fixed       固定切分（對照組），每張卡只放 1 個 7B + 1 個 3B，沒放上卡的模型收到的請求直接算失敗，見 fixed.yaml
#   naive       單純隨用隨借：kvcached + 休眠，請求先到先送，喚醒時空間不夠就讓位
#   paper       論文的排程 + 讓位，Algorithm 1 建議搬卡時不搬
#   migrate_lo  同 paper，加上真的搬卡（每張卡多開一份備份，見 migrate.yaml），搬移門檻 THRESHOLD_LO
#   migrate_hi  同上，搬移門檻 THRESHOLD_HI
# #112 的「連續醒著時間上限」讓達標比例變低，這次不加。
# 五種都經過 router，請求到達後 REJECT_AFTER_S 秒還沒回第一個字就回 503（太忙），算未達標，另外統計拒絕比例。
# 每輪重開一次模型，依序用 1、2、4、8 倍速重播；TTFT 目標 2 秒。每種各跑 3 輪，每輪換一個順序。輸出一律寫到 $RESULT_DIR。
#SBATCH --job-name=vt-oversub-migrate
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=09:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up

EXP=experiments/oversub-migrate
SCALES="1 0.5 0.25 0.125"  # 1、2、4、8 倍速，由輕到重
TTFT_SLO_S=2
REJECT_AFTER_S=10  # 目標的 5 倍；#100 最慢 5% 要等 16 到 112 秒，真實服務不會讓人等這麼久
# 讓位的記憶體預算沿用 #100（main-oversub/run.sbatch 有推算）：每個模型算「權重 + 0.5 GiB」、每卡上限 22 GiB，
# 7B + 3B 放得下，7B + 7B、7B + 3B + 3B 放不下。搬卡組每卡多一份睡著的備份，KV cache 能用的空間少約 2 GiB
USABLE_GIB=22
OVERHEAD_GIB=0.5
# 搬移門檻：Algorithm 1 的 KVPR 差距，新卡要比原卡低超過這個值才搬。由 plan_backups.py 離線模擬決定：
# 0.003 幾乎照建議都搬（含 3B 的小幅平衡），0.1 只剩放不下、非搬不可的 7B。比較兩者看 3B 的小幅搬移有沒有幫助
THRESHOLD_LO=0.003
THRESHOLD_HI=0.1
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
    fixed) cfg=fixed.yaml; policy=naive ;;
    migrate_lo) cfg=migrate.yaml; policy=paper; extra=(--migration-threshold "$THRESHOLD_LO") ;;
    migrate_hi) cfg=migrate.yaml; policy=paper; extra=(--migration-threshold "$THRESHOLD_HI") ;;
  esac
  # 固定切分不休眠，不給記憶體預算；其他都照 #100 的預算讓位
  [ "$1" != fixed ] && extra+=(--usable-gib "$USABLE_GIB" --overhead-gib "$OVERHEAD_GIB")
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
  # 固定切分沒放上卡的模型指向沒有服務的網址（port 1），請求一送出就連線失敗，算未達標
  endpoints="$out/endpoints-replay.json"
  python3 -c "
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
have = {m['name'] for m in d['models']}
want = {json.loads(line)['model'] for line in open(sys.argv[2], encoding='utf-8')}
d['models'] += [{'name': n, 'url': 'http://127.0.0.1:1', 'not_deployed': True} for n in sorted(want - have)]
json.dump(d, open(sys.argv[3], 'w', encoding='utf-8'), indent=2)
" "$out/router/endpoints.json" "$RESULT_DIR/trace.jsonl" "$endpoints"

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
ORDERS=("fixed naive paper migrate_lo migrate_hi"
        "migrate_hi migrate_lo paper naive fixed"
        "paper migrate_hi fixed migrate_lo naive")
# RUNS 只跑指定的「設定:第幾輪」（例如 "fixed:3 naive:3"），給補跑中斷的輪次用（見 experiments/oversub-migrate-fill/）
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
