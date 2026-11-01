#!/bin/bash
# 超賣主實驗（issue #100）：每張卡 2 個 7B + 2 個 3B（權重約 40 GiB，超過 32 GB），2 張卡共 8 個模型，重播 traces/real-4gpu.jsonl。
# 四種做法：
#   fixed  固定切分（對照組），每張卡只放 1 個 7B + 1 個 3B，沒放上卡的模型收到的請求直接算失敗，見 fixed.yaml
#   naive  單純隨用隨借：kvcached + 休眠，請求先到先送，喚醒時空間不夠就讓位
#   paper  論文的排程 + 讓位
#   author 作者公開程式的排程 + 讓位
# 讓位與記憶體預算見 router/README.md 的「超賣」一節。每輪重開一次模型，依序用 1、2、4、8 倍速重播；TTFT 目標 2 秒。
# 四種做法各跑 3 輪，每輪換一個順序。輸出一律寫到 $RESULT_DIR。
#SBATCH --job-name=vt-main-oversub
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=06:30:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up

EXP=experiments/main-oversub
SCALES="1 0.5 0.25 0.125"  # 1、2、4、8 倍速，由輕到重
TTFT_SLO_S=2
# 讓位的記憶體預算，依 #102 oversub-prep 的實測：一張卡 32,607 MiB，4 個模型全睡著仍佔約 7.8 GiB；
# 叫醒 7B 多 14.5 GiB、3B 多 6.0 GiB（比權重多約 0.3 GiB），7B + 3B 醒著時只剩約 3.3 GiB 給 KV cache 與 PyTorch 暫存。
# 每個模型算「權重 + 0.5 GiB」、每卡上限 22 GiB：7B + 3B（20.95）、3B + 3B（12.5）放得下，
# 7B + 7B（29.4）、7B + 3B + 3B（27.2）放不下，正好跟實測放得下的組合一樣。
USABLE_GIB=22
OVERHEAD_GIB=0.5
ROUTER_PORT=$((30000 + SLURM_JOB_ID % 1000))
any_failed=0

python3 -c "
import json, sys
with open(sys.argv[1], encoding='utf-8') as src, open(sys.argv[2], 'w', encoding='utf-8') as dst:
    for line in src:
        row = json.loads(line); row['ttft_slo_s'] = float(sys.argv[3])
        dst.write(json.dumps(row, ensure_ascii=False) + '\n')
" traces/real-4gpu.jsonl "$RESULT_DIR/trace.jsonl" "$TTFT_SLO_S"

IFS=, read -r GPU_A GPU_B _ <<< "${CUDA_VISIBLE_DEVICES:-0,1}"

run_round() {  # $1 做法 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" cfg=models.yaml launcher router="" mem scale endpoints
  [ "$1" = fixed ] && cfg=fixed.yaml
  mkdir -p "$out"
  sed -e "s/gpu: 0,/gpu: $GPU_A,/" -e "s/gpu: 1,/gpu: $GPU_B,/" "$EXP/$cfg" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 第 $2 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 2
  done

  if [ "$1" = fixed ]; then
    # 沒放上卡的模型指向沒有服務的網址（port 1），請求一送出就連線失敗，算未達標
    endpoints="$out/endpoints-replay.json"
    python3 -c "
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
have = {m['name'] for m in d['models']}
want = {json.loads(line)['model'] for line in open(sys.argv[2], encoding='utf-8')}
d['models'] += [{'name': n, 'url': 'http://127.0.0.1:1', 'not_deployed': True} for n in sorted(want - have)]
json.dump(d, open(sys.argv[3], 'w', encoding='utf-8'), indent=2)
" "$out/endpoints.json" "$RESULT_DIR/trace.jsonl" "$endpoints"
  else
    mkdir -p "$out/router"
    python3 -m router --endpoints "$out/endpoints.json" --policy "$1" --ttft-slo-s "$TTFT_SLO_S" \
      --usable-gib "$USABLE_GIB" --overhead-gib "$OVERHEAD_GIB" \
      --port "$ROUTER_PORT" --out-dir "$out/router" > "$out/router.log" 2>&1 &
    router=$!
    for _ in $(seq 60); do [ -f "$out/router/endpoints.json" ] && break; sleep 0.5; done
    if [ ! -f "$out/router/endpoints.json" ]; then
      echo "[$(date +%T)] $1 第 $2 輪 router 沒有啟動，見 router.log"; any_failed=1
      kill "$router" 2>/dev/null; kill -TERM "$launcher"; wait "$launcher"; return
    fi
    endpoints="$out/router/endpoints.json"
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
    python3 -m replay --trace "$RESULT_DIR/trace.jsonl" --endpoints "$endpoints" \
      --out-dir "$out/scale-$scale" --time-scale "$scale" --ignore-eos --max-inflight 1024 --timeout-s 300 \
      > "$out/replay-$scale.log" 2>&1
    [ $? -ge 2 ] && { echo "[$(date +%T)] $1 第 $2 輪 $scale 倍時間：重播出錯，見 replay-$scale.log"; any_failed=1; }
    echo "[$(date +%T)] $1 第 $2 輪，時間乘數 $scale：重播結束"
    sleep 30
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  if [ -n "$router" ]; then
    kill -0 "$router" 2>/dev/null || { echo "[$(date +%T)] $1 第 $2 輪 router 中途結束，見 router.log"; any_failed=1; }
    kill "$router" 2>/dev/null; wait "$router" 2>/dev/null
  fi
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10
}

# 每輪換一個順序，避免某種做法總是排在機器剛開機或跑很久之後
ORDERS=("fixed naive paper author" "author paper naive fixed" "paper fixed author naive")
for round in 1 2 3; do
  for mode in ${ORDERS[$((round - 1))]}; do
    run_round "$mode" "$round"
  done
done

python3 experiments/main-baseline/summarize.py "$RESULT_DIR" || any_failed=1
exit $any_failed
