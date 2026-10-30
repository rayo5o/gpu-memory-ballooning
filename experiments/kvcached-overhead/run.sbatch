#!/bin/bash
# 量 kvcached 本身的額外開銷（issue #7）：同一張卡開兩個模型，兩個一起壓測，比較 fixed（各固定切 45%，對照組）與 kvcached 的延遲。
# 每個模型每秒 5、10、20、40 個請求各壓 30 秒；兩種模式交錯各跑 3 輪。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-kvc-overhead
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

EXP=experiments/kvcached-overhead
RATES="5 10 20 40"
DURATION=30  # 每種速率送 rate*DURATION 個請求
GPU=${CUDA_VISIBLE_DEVICES:-0}  # Slurm 分到的卡；launch.py 會把它設成模型的 CUDA_VISIBLE_DEVICES
any_failed=0

bench() {  # $1 模型名稱（models.yaml 的 name） $2 port $3 速率 $4 輸出目錄
  vllm bench serve --backend vllm --model "$(model_of "$1")" --served-model-name "$1" --port "$2" \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts $(($3 * DURATION)) --request-rate "$3" \
    --save-result --result-dir "$4" --result-filename "$1-rate$3.json" > "$4/$1-rate$3.log" 2>&1
}

model_of() { grep -o "name: $1, model: [^,]*" "$EXP/models.yaml" | sed 's/.*model: //'; }
port_of() { python3 -c "import json,sys; print(next(m['port'] for m in json.load(open(sys.argv[1]))['models'] if m['name']==sys.argv[2]))" "$1" "$2"; }

run_round() {  # $1 模式 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" launcher mem rate ps pl bs bl
  mkdir -p "$out"
  sed -e "s/^mode: .*/mode: $1/" -e "s/gpu: 0,/gpu: $GPU,/" "$EXP/models.yaml" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 第 $2 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 1
  done
  ps=$(port_of "$out/endpoints.json" small); pl=$(port_of "$out/endpoints.json" large)

  # 每 0.5 秒記一次各程式的 GPU 記憶體（MiB）
  ( while true; do
      t=$(date +%s.%N)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
      sleep 0.5
    done ) > "$out/mem.csv" &
  mem=$!

  # 暖機：剛開好的第一批請求會比較慢，不算進結果
  mkdir -p "$out/warmup"
  bench small "$ps" 2 "$out/warmup" & bs=$!
  bench large "$pl" 2 "$out/warmup" & bl=$!
  wait "$bs" "$bl"

  for rate in $RATES; do
    echo "$(date +%s.%N) rate$rate" >> "$out/phases.txt"
    bench small "$ps" "$rate" "$out" & bs=$!
    bench large "$pl" "$rate" "$out" & bl=$!
    wait "$bs" || any_failed=1
    wait "$bl" || any_failed=1
    echo "[$(date +%T)] $1 第 $2 輪，每秒 $rate 個請求：壓測結束"
    sleep 15  # 讓上一段的請求和記憶體回收完再進下一段
  done
  echo "$(date +%s.%N) end" >> "$out/phases.txt"

  kill "$mem" 2>/dev/null
  kill -TERM "$launcher"; wait "$launcher"
  sleep 10  # 等 GPU 記憶體釋放乾淨再開下一輪
}

# 兩種模式交錯跑，避免「後跑的那種剛好遇到機器比較忙」造成偏差
for round in 1 2 3; do
  if [ $((round % 2)) -eq 1 ]; then modes="fixed kvcached"; else modes="kvcached fixed"; fi
  for mode in $modes; do
    run_round "$mode" "$round"
  done
done

# 把每份壓測結果整理成一張表，畫圖和寫摘要直接讀它
python3 - "$RESULT_DIR" <<'EOF' || any_failed=1
import csv, json, re, sys
from pathlib import Path
root = Path(sys.argv[1])
keys = ["completed", "failed", "duration", "request_throughput", "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms"]
rows = []
for f in sorted(root.glob("*-*/*-rate*.json")):
    mode, rnd = f.parent.name.rsplit("-", 1)
    model, rate = re.fullmatch(r"(.+)-rate(\d+)\.json", f.name).groups()
    d = json.load(open(f))
    rows.append({"mode": mode, "round": int(rnd), "model": model, "rate": int(rate), **{k: d.get(k) for k in keys}})
rows.sort(key=lambda r: (r["mode"], r["model"], r["rate"], r["round"]))
with open(root / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["mode", "round", "model", "rate", *keys])
    w.writeheader(); w.writerows(rows)
print(f"results.csv：{len(rows)} 筆（預期 2 模式 x 3 輪 x 2 模型 x 4 速率 = 48 筆）")
EOF
exit $any_failed
