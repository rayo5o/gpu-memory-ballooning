#!/bin/bash
# kvcached-overhead 的補跑（issue #7）：原本 fixed 各切 45% 在每秒 40 個請求時 3 輪有 2 輪 OOM。
# 這次 fixed 改成各切 40%，只跑每秒 40 個請求，3 輪。對照組是原結果裡同速率的 kvcached 3 輪。
# 模型與壓測參數沿用 experiments/kvcached-overhead/。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-kvc-fixed40
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1

EXP=experiments/kvcached-overhead
LABEL=fixed40  # 結果資料夾與 results.csv 的 mode 欄用這個名字，跟原本的 fixed（45%）分開
RATE=40
DURATION=30
GPU=${CUDA_VISIBLE_DEVICES:-0}
any_failed=0

model_of() { grep -o "name: $1, model: [^,]*" "$EXP/models.yaml" | sed 's/.*model: //'; }
port_of() { python3 -c "import json,sys; print(next(m['port'] for m in json.load(open(sys.argv[1]))['models'] if m['name']==sys.argv[2]))" "$1" "$2"; }

bench() {  # $1 模型名稱（models.yaml 的 name） $2 port $3 速率 $4 輸出目錄
  vllm bench serve --backend vllm --model "$(model_of "$1")" --served-model-name "$1" --port "$2" \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts $(($3 * DURATION)) --request-rate "$3" \
    --save-result --result-dir "$4" --result-filename "$1-rate$3.json" > "$4/$1-rate$3.log" 2>&1
}

run_round() {  # $1 第幾輪
  local out="$RESULT_DIR/$LABEL-$1" launcher mem ps pl bs bl
  mkdir -p "$out"
  sed -e "s/^mode: .*/mode: fixed/" -e "s/gpu: 0,/gpu: $GPU,/" \
      -e "s/gpu_memory_utilization: 0.45/gpu_memory_utilization: 0.40/" "$EXP/models.yaml" > "$out/models.yaml"
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] 第 $1 輪啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1; return
    fi
    sleep 1
  done
  ps=$(port_of "$out/endpoints.json" small); pl=$(port_of "$out/endpoints.json" large)

  ( while true; do
      t=$(date +%s.%N)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$t,/"
      sleep 0.5
    done ) > "$out/mem.csv" &
  mem=$!

  mkdir -p "$out/warmup"
  bench small "$ps" 2 "$out/warmup" & bs=$!
  bench large "$pl" 2 "$out/warmup" & bl=$!
  wait "$bs" "$bl"

  echo "$(date +%s.%N) rate$RATE" >> "$out/phases.txt"
  bench small "$ps" "$RATE" "$out" & bs=$!
  bench large "$pl" "$RATE" "$out" & bl=$!
  wait "$bs" || any_failed=1
  wait "$bl" || any_failed=1
  echo "$(date +%s.%N) end" >> "$out/phases.txt"
  echo "[$(date +%T)] 第 $1 輪，每秒 $RATE 個請求：壓測結束，$(tail -1 "$out/launch.log")"

  kill "$mem" 2>/dev/null
  kill -TERM "$launcher" 2>/dev/null; wait "$launcher"
  sleep 10
}

for round in 1 2 3; do
  run_round "$round"
done

# 格式跟 kvcached-overhead 的 results.csv 一樣，畫圖腳本可以一起讀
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
bad = sum(1 for r in rows if r["failed"])
print(f"results.csv：{len(rows)} 筆（預期 3 輪 x 2 模型 = 6 筆），有請求失敗的 {bad} 筆")
EOF
exit $any_failed
