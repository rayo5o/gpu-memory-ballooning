#!/bin/bash
# #156 爆記憶體時多出來的約 6 GB 是什麼（issue #172）。
# #156（4 張 5090、照熱度讓位、每卡預算 22 GiB）有一張卡在一個 3B 醒著時喚醒 7B，整張卡用到 31.9 GB，
# 但各模型程式加總只有約 26 GB。爆掉時同一個 job 已經休眠、喚醒過很多次（門檻 20% 跑完 4 種速度之後）。
# 成員的預期：這是休眠沒有還乾淨的部分，休眠、喚醒越多次累積越多；猜錯標準：差額不隨次數變多。
# 做法：1 張 5090 放跟 #156 每張卡相同的 2 個 7B + 2 個 3B（models.yaml），由 cycle.py 反覆
# 「喚醒 3B → 壓測或不壓測 → 喚醒 7B → 兩個都休眠」8 圈，sampler.py 每 0.5 秒記整張卡、每個模型、kvcached 的用量。
# 兩組各 3 輪、順序交錯：stress（3B 壓測，#156 的情況）、control（3B 只回 5 個短請求）。每輪重開全部模型。
# 輸出一律寫到 $RESULT_DIR（runner 會設定），每輪一個資料夾 <組>-<輪>。
#SBATCH --job-name=vt-mem-gap
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
set -uo pipefail  # 不用 -e：某一輪爆記憶體也是結果，要記下來繼續跑下一輪

RESULT_DIR=${RESULT_DIR:?RESULT_DIR 沒設定，請透過跑實驗 issue 執行}
cd "$SLURM_SUBMIT_DIR"  # runner 在 repo 根目錄送 job
source /work/ray/vt-final/venv/bin/activate
export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1  # 打開 /sleep、/wake_up、/collective_rpc
EXP=experiments/mem-gap
export PYTHONPATH="$PWD/experiments/release-idle${PYTHONPATH:+:$PYTHONPATH}"  # 讓 vLLM 找得到 mem_ext.py
CYCLES=${CYCLES:-8}
MODELS=large-0,small-0,large-1,small-1
GPU=${CUDA_VISIBLE_DEVICES:-0}
GPU=${GPU%%,*}
IPC="kvc_${SLURM_JOB_ID}_gpu${GPU}"  # launch.py 給同卡模型的 kvcached 名稱
any_failed=0

run_round() {  # $1 組（stress 或 control） $2 第幾輪
  local out="$RESULT_DIR/$1-$2" where="$1 第 $2 輪" launcher sampler rc
  mkdir -p "$out"
  rm -f /dev/shm/"$IPC"*  # 上一輪留下的 kvcached 用量檔，不清掉會讀到舊數字
  sed "s/gpu: 0,/gpu: $GPU,/" "$EXP/models.yaml" > "$out/models.yaml"
  # 先開記錄再開模型，才看得到什麼都還沒開時整張卡用了多少
  python3 "$EXP/sampler.py" "$out/mem.csv" --endpoints "$out/endpoints.json" --ipc "$IPC" --models "$MODELS" &
  sampler=$!
  sleep 5
  python3 launch/launch.py "$out/models.yaml" --out-dir "$out" --timeout 900 > "$out/launch.log" 2>&1 &
  launcher=$!
  while [ ! -f "$out/endpoints.json" ]; do
    if ! kill -0 "$launcher" 2>/dev/null; then
      echo "[$(date +%T)] ${where}啟動失敗：$(tail -1 "$out/launch.log")"; any_failed=1
      kill "$sampler" 2>/dev/null; return
    fi
    sleep 2
  done

  python3 "$EXP/cycle.py" --endpoints "$out/endpoints.json" --out-dir "$out" --arm "$1" --cycles "$CYCLES" \
    > "$out/cycle.log" 2>&1
  rc=$?
  if [ $rc -eq 3 ]; then
    echo "[$(date +%T)] $where 有模型中途掛掉，見 $out/cycle.log 和 server_*.log"
  elif [ $rc -ne 0 ]; then
    echo "[$(date +%T)] $where cycle.py 出錯（結束碼 $rc），見 cycle.log"; any_failed=1
  else
    echo "[$(date +%T)] $where 完成 $CYCLES 圈"
  fi

  kill -TERM "$launcher" 2>/dev/null; wait "$launcher" 2>/dev/null
  sleep 10  # 多記 10 秒：全部關掉之後整張卡有沒有回到開始前
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
}

ORDERS=("stress control" "control stress" "stress control")
RUNS=""
for round in 1 2 3; do
  for arm in ${ORDERS[$((round - 1))]}; do RUNS+="$arm:$round "; done
done
echo "$RUNS" > "$RESULT_DIR/runs.txt"  # check.py 照這份檢查
for run in $RUNS; do
  run_round "${run%%:*}" "${run##*:}"
done

python3 "$EXP/summarize.py" "$RESULT_DIR" || any_failed=1
python3 "$EXP/plot.py" "$RESULT_DIR" || any_failed=1  # 畫不出圖就算失敗，matplotlib 已裝進共用環境（env/requirements.lock）
exit $any_failed
