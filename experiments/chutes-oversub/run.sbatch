#!/bin/bash
# 換一份流量重跑超賣主實驗（issue #171）：設定跟 #110（main-oversub）完全相同，只把 traces/real-4gpu.jsonl 換成
# traces/chutes-4gpu.jsonl（Chutes 公開流量做的第二份流量，產生方式見 traces/README.md）。
# 2 張卡、每卡 2 個 7B + 2 個 3B、每卡預算 22 GiB、1、2、4、8 倍速、TTFT 目標 2 秒。四種做法：
#   fixed     固定切分（對照組），每張卡只放請求最多的 1 個 7B + 1 個 3B，見 fixed.yaml
#   naive     單純隨用隨借
#   paper     論文的排程 + 讓位
#   heat_t50  照熱度讓位，門檻 50%（#150，跟 #152 的 heat_t50 相同）
# 結果資料夾跟 #110、#152 同樣命名（<做法>-<輪>），plots/ 與 plots/thresholds.py 可以直接讀。輸出一律寫到 $RESULT_DIR。
#SBATCH --job-name=vt-chutes-oversub
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up

EXP=experiments/chutes-oversub
BASE=experiments/main-oversub  # 動態做法的模型設定與記憶體預算沿用 #110，數字的由來見那裡的 run.sbatch
TRACE=traces/chutes-4gpu.jsonl
SCALES="1 0.5 0.25 0.125"  # 1、2、4、8 倍速，由輕到重
TTFT_SLO_S=2
USABLE_GIB=22
OVERHEAD_GIB=0.5
HEAT_THRESHOLD=0.5
ROUTER_PORT=$((30000 + SLURM_JOB_ID % 1000))
any_failed=0

python3 -c "
import json, sys
with open(sys.argv[1], encoding='utf-8') as src, open(sys.argv[2], 'w', encoding='utf-8') as dst:
    for line in src:
        row = json.loads(line); row['ttft_slo_s'] = float(sys.argv[3])
        dst.write(json.dumps(row, ensure_ascii=False) + '\n')
" "$TRACE" "$RESULT_DIR/trace.jsonl" "$TTFT_SLO_S"

IFS=, read -r GPU_A GPU_B _ <<< "${CUDA_VISIBLE_DEVICES:-0,1}"

run_round() {  # $1 做法（資料夾名稱） $2 第幾輪
  local out="$RESULT_DIR/$1-$2" cfg="$BASE/models.yaml" launcher router="" mem scale endpoints policy
  [ "$1" = fixed ] && cfg="$EXP/fixed.yaml"
  mkdir -p "$out"
  sed -e "s/gpu: 0,/gpu: $GPU_A,/" -e "s/gpu: 1,/gpu: $GPU_B,/" "$cfg" > "$out/models.yaml"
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
    policy=(--policy "$1")
    [ "$1" = heat_t50 ] && policy=(--policy heat --heat-threshold "$HEAT_THRESHOLD")
    mkdir -p "$out/router"
    python3 -m router --endpoints "$out/endpoints.json" "${policy[@]}" --ttft-slo-s "$TTFT_SLO_S" \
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
ORDERS=("fixed naive paper heat_t50" "heat_t50 paper naive fixed" "paper fixed heat_t50 naive")
for round in 1 2 3; do
  for mode in ${ORDERS[$((round - 1))]}; do
    run_round "$mode" "$round"
  done
done

python3 experiments/main-baseline/summarize.py "$RESULT_DIR" || any_failed=1
exit $any_failed
