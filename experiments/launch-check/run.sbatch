#!/bin/bash
# 驗證 launch/launch.py（issue #6）：在 4 張卡上一次開起 8 個模型，每個問一句確認能回答，再全部關掉。
# kvcached 與固定切分（fixed）兩種模式各跑 3 輪，記錄全部就緒花幾秒。輸出一律寫到 $RESULT_DIR（runner 會設定）。
#SBATCH --job-name=vt-launch-check
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:00:00
set -uo pipefail  # 不用 -e：某一輪失敗也要記下來，繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1

echo "mode,round,startup_s,answered,total" > "$RESULT_DIR/results.csv"
any_failed=0

run_round() {  # $1 模式 $2 第幾輪
  local out="$RESULT_DIR/$1-$2" t0 launcher n answered=0 total=0
  mkdir -p "$out"
  sed "s/^mode: .*/mode: $1/" launch/models.yaml > "$out/models.yaml"
  t0=$(date +%s.%N)
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] $1 第 $2 輪啟動失敗：$(tail -1 "$out/launch.log")"
      echo "$1,$2,,0,8" >> "$RESULT_DIR/results.csv"; any_failed=1; return
    fi
    sleep 1
  done
  local startup; startup=$(python3 -c "import time; print(round(time.time() - $t0, 1))")
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits > "$out/mem.csv"

  # 每個模型問一句，有回文字就算能回答
  while read -r name url; do
    total=$((total + 1))
    if curl -sf -m 60 "$url/v1/chat/completions" -H 'Content-Type: application/json' \
         -d "{\"model\":\"$name\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":16}" \
         > "$out/reply_$name.json" \
       && python3 -c "import json,sys; assert json.load(open(sys.argv[1]))['choices'][0]['message']['content']" "$out/reply_$name.json"; then
      answered=$((answered + 1))
    fi
  done < <(python3 -c "import json,sys; [print(m['name'], m['url']) for m in json.load(open(sys.argv[1]))['models']]" "$out/endpoints.json")

  kill -TERM "$launcher"; wait "$launcher"
  echo "[$(date +%T)] $1 第 $2 輪：${startup} 秒全部就緒，$answered/$total 個模型有回答"
  echo "$1,$2,$startup,$answered,$total" >> "$RESULT_DIR/results.csv"
  [ "$answered" -eq "$total" ] || any_failed=1
  sleep 10  # 等 GPU 記憶體釋放乾淨再開下一輪
}

for round in 1 2 3; do
  for mode in kvcached fixed; do
    run_round "$mode" "$round"
  done
done
exit $any_failed
