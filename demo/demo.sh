#!/bin/bash
# GPU4 實機 demo：同一份真實流量同時送進兩張卡，左邊單純隨用隨借（#110 的 naive），右邊照熱度讓位（#152，門檻 50%）。
# 設定照 experiments/main-oversub 和 experiments/main-heat 抄：每張卡 2 個 7B + 2 個 3B（原實驗 GPU 1 的 4 個模型），
# --usable-gib 22、--overhead-gib 0.5、TTFT 目標 2 秒、4 倍速、--max-inflight 1024、--timeout-s 300。
#
# 用法：
#   sbatch demo/job.sbatch            拿 2 張卡，在背景開好模型和 router（bash demo.sh job），等到 stop
#   bash demo/demo.sh show            錄影那段：開場、從零啟動 vs 叫醒、還原起跑點、兩邊同時送流量、結果
#   bash demo/demo.sh stop            讓 job 收工
# 筆電測試（假伺服器，不用 GPU）：FAKE=1 RUN=<資料夾> bash demo/demo.sh job，另一個視窗 FAKE=1 RUN=... bash demo/demo.sh show
set -uo pipefail

DEMO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$DEMO/site.env" ] && source "$DEMO/site.env"  # GPU4 上寫 CODE=<repo 的位置>
CODE=${CODE:-$(cd "$DEMO/.." && pwd)}  # repo 根目錄（router、replay、launch 的程式）
FAKE=${FAKE:-0}
JOB=${SLURM_JOB_ID:-${DEMO_JOB:-local}}
RUN=${RUN:-$DEMO/run-$JOB}
PY=${PY:-python3}
BASE=$((21000 + (${JOB//[!0-9]/0} % 100) * 50))
PORT_L=$BASE PORT_R=$((BASE + 10)) ROUTER_L=$((BASE + 30)) ROUTER_R=$((BASE + 31)) PORT_COLD=$((BASE + 40))
SCALE=0.25
COUNTDOWN=${COUNTDOWN:-8}   # 畫面出來到流量開始的秒數，留給旁白介紹畫面
TITLE_S=${TITLE_S:-5}
COLD=${COLD:-1}              # 0 = 跳過「從零啟動 vs 叫醒」

C=$'\033[36m' B=$'\033[1m' D=$'\033[2m' Y=$'\033[33m' R=$'\033[0m'
cmd() { echo "${C}\$ $*${R}"; }          # 印出接下來實際要跑的指令
note() { echo "${D}# $*${R}"; }
now() { date +%s.%N; }
stop_pid() {  # Linux 用 kill；筆電（Git Bash）上 kill 關不掉底下的 Windows 程式，改用 taskkill
  if [ -r "/proc/$1/winpid" ] && command -v taskkill > /dev/null; then taskkill //F //T //PID "$(cat /proc/$1/winpid)" > /dev/null 2>&1
  else kill -TERM "$1" 2>/dev/null; fi
}
calc() { awk "BEGIN { printf \"%.3f\", $* }"; }  # 小數運算（不靠 bc）

setup_env() {
  if [ "$FAKE" != 1 ]; then
    source /work/ray/vt-final/venv/bin/activate
    export HF_HOME=/work/ray/hf HF_HUB_OFFLINE=1 VLLM_SERVER_DEV_MODE=1
  fi
}

# ---------- job：在 Slurm job 裡開好模型和 router，等 stop ----------
job() {
  setup_env
  mkdir -p "$RUN"
  local pids=()
  cleanup() {
    echo "[$(date +%T)] 收工：關閉 router 與模型"
    for p in "${pids[@]}"; do stop_pid "$p"; done
    wait 2>/dev/null
    rm -f "$RUN/ready"
  }
  trap cleanup EXIT

  if [ "$FAKE" = 1 ]; then
    GPU_L=0 GPU_R=1 UUID_L=fake-l UUID_R=fake-r
  else
    IFS=, read -r GPU_L GPU_R _ <<< "${CUDA_VISIBLE_DEVICES:?沒有分到卡}"
    UUID_L=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$GPU_L" '$1==i{print $2}')
    UUID_R=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$GPU_R" '$1==i{print $2}')
  fi
  printf 'GPU_L=%s\nGPU_R=%s\nUUID_L=%s\nUUID_R=%s\nJOB=%s\n' "$GPU_L" "$GPU_R" "$UUID_L" "$UUID_R" "$JOB" > "$RUN/gpus.env"
  (cd "$CODE" && $PY "$DEMO/make_inputs.py" "$CODE" "$RUN" "$GPU_L" "$GPU_R") || exit 1

  local side port
  for side in naive heat; do
    mkdir -p "$RUN/$side"
    port=$([ $side = naive ] && echo $PORT_L || echo $PORT_R)
    if [ "$FAKE" = 1 ]; then
      $PY - "$RUN" "$side" "$port" <<'EOF'
import json, sys, yaml
run, side, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(open(f"{run}/models-{side}.yaml", encoding="utf-8"))
models = [{"name": m["name"], "model": m["model"], "gpu": m["gpu"], "port": port + i,
           "url": f"http://127.0.0.1:{port + i}", "asleep": True} for i, m in enumerate(cfg["models"])]
json.dump({"mode": "kvcached", "models": models}, open(f"{run}/{side}/endpoints.json.tmp", "w"), indent=2)
EOF
      local i=0
      while read -r size; do
        $PY "$DEMO/fake_vllm.py" $((port + i)) "$size" > "$RUN/$side/fake-$i.log" 2>&1 &
        pids+=($!); i=$((i + 1))
      done < <(grep -o '[0-9]B-Instruct' "$RUN/models-$side.yaml" | cut -c1-2)
      sleep 2; mv "$RUN/$side/endpoints.json.tmp" "$RUN/$side/endpoints.json"
    else
      (cd "$CODE" && exec $PY launch/launch.py "$RUN/models-$side.yaml" --out-dir "$RUN/$side" --base-port "$port" \
        --timeout 900 > "$RUN/$side/launch.log" 2>&1) &
      pids+=($!)
    fi
  done
  for side in naive heat; do
    while [ ! -f "$RUN/$side/endpoints.json" ]; do
      for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { echo "啟動失敗，見 $RUN/$side/launch.log"; exit 1; }; done
      sleep 2
    done
    echo "[$(date +%T)] $side 的 4 個模型都開好了（都在睡）"
  done

  local routers=() take=1
  start_routers() {
    routers=()
    for side in naive heat; do
      local extra=() rport=$ROUTER_L
      [ $side = heat ] && extra=(--heat-threshold 0.5) rport=$ROUTER_R
      mkdir -p "$RUN/$side/router"
      (cd "$CODE" && exec $PY -m router --endpoints "$RUN/$side/endpoints.json" --policy $side "${extra[@]}" \
        --ttft-slo-s 2 --usable-gib 22 --overhead-gib 0.5 --port $rport --out-dir "$RUN/$side/router" \
        > "$RUN/$side/router.log" 2>&1) &
      routers+=($!)
    done
    for side in naive heat; do
      for _ in $(seq 60); do [ -f "$RUN/$side/router/endpoints.json" ] && break; sleep 0.5; done
      [ -f "$RUN/$side/router/endpoints.json" ] || { echo "$side 的 router 沒有啟動，見 $RUN/$side/router.log"; exit 1; }
    done
  }
  start_routers
  pids+=("${routers[@]}")
  touch "$RUN/ready"
  echo "[$(date +%T)] 準備好了：可以開始錄（bash demo/demo.sh show），收工用 bash demo/demo.sh stop"
  while [ ! -f "$RUN/stop" ]; do
    if [ -f "$RUN/reset" ]; then
      # 重錄：關掉 router，把醒著的模型叫去睡，上一次的紀錄改名保留，再開新的 router，回到剛準備好的狀態
      rm -f "$RUN/ready"
      for p in "${routers[@]}"; do stop_pid "$p"; wait "$p" 2>/dev/null; done
      for side in naive heat; do
        $PY - "$RUN/$side" <<'EOF'
import json, sys, urllib.request
d = sys.argv[1]
awake = {}
for line in open(f"{d}/router/events.jsonl", encoding="utf-8"):
    e = json.loads(line)
    if e["event"] in ("wake", "sleep") and e.get("ok"):
        awake[e["model"]] = e["event"] == "wake"
urls = {m["name"]: m["url"] for m in json.load(open(f"{d}/endpoints.json", encoding="utf-8"))["models"]}
for name, up in awake.items():
    if up:
        urllib.request.urlopen(urllib.request.Request(urls[name] + "/sleep?level=1", data=b"", method="POST"), timeout=60)
        print(f"{name} 已叫去睡")
EOF
        for f in router router.log replay replay.log replay.done; do
          [ -e "$RUN/$side/$f" ] && mv "$RUN/$side/$f" "$RUN/$side/take$take-$f"
        done
      done
      take=$((take + 1))
      start_routers
      pids+=("${routers[@]}")
      rm -f "$RUN/reset"
      touch "$RUN/ready"
      echo "[$(date +%T)] 已重置，可以重錄（第 $take 次）"
    fi
    sleep 2
  done
}

# ---------- show：錄影那段 ----------
cold_start() {
  local log="$RUN/cold.log" t_start t_ready t_sleep t_wake pid el
  echo
  echo "${B}一、從零開一個模型 vs 叫醒睡著的模型${R}"
  note "另外開一個 7B 模型示範，示範完就關掉，不影響後面的實驗"
  cmd "vllm serve Qwen/Qwen2.5-7B-Instruct --enable-sleep-mode --max-model-len 2048 --port $PORT_COLD"
  t_start=$(now)
  CUDA_VISIBLE_DEVICES=$UUID_L ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_IPC_NAME="kvc_demo_cold_$JOB" \
    vllm serve Qwen/Qwen2.5-7B-Instruct --port $PORT_COLD --served-model-name cold-7b --no-enable-prefix-caching \
    --max-model-len 2048 --enable-sleep-mode > "$log" 2>&1 &
  pid=$!
  while ! curl -sf "localhost:$PORT_COLD/health" > /dev/null; do
    el=$(calc "$(now) - $t_start")
    printf '\r  從零啟動中：%5.1f 秒' "$el"
    if ! kill -0 $pid 2>/dev/null || [ "${el%.*}" -ge 180 ]; then
      echo; echo "  ${Y}啟動失敗，跳過這段（見 $log）${R}"; kill $pid 2>/dev/null; return
    fi
    sleep 0.2
  done
  t_ready=$(calc "$(now) - $t_start")
  printf '\r  從零啟動中：%5.1f 秒\n' "$t_ready"
  echo "  ${B}從零開好：$(printf %.1f "$t_ready") 秒${R}"
  echo "$t_ready" > "$RUN/cold_s"
  note "示範完先關掉；等一下叫醒實驗用的模型時，畫面會印出叫醒花多久"
  kill -TERM $pid 2>/dev/null
  for _ in $(seq 40); do kill -0 $pid 2>/dev/null || break; sleep 0.5; done
  kill -KILL $pid 2>/dev/null
  sleep 1
}

show() {
  setup_env
  [ -f "$RUN/ready" ] || { echo "還沒準備好：先用 sbatch demo/job.sbatch 開好模型（$RUN/ready 不存在）"; exit 1; }
  source "$RUN/gpus.env"
  if [ -e "$RUN/naive/replay" ] || [ -e "$RUN/heat/replay" ]; then
    echo "上一次的流量已經跑過，router 的狀態不是起跑點了。先跑 bash demo/demo.sh reset 再錄"; exit 1
  fi
  rm -f "$RUN/traffic_start"
  clear
  echo "${B}GPU 記憶體氣球：一張顯示卡塞不下所有模型時，誰該醒著？${R}"
  echo
  note "事前已在背景開好兩組模型（各 4 個，都在睡）和兩個 router（負責分派請求、決定誰醒著）："
  cmd "python3 launch/launch.py models-naive.yaml   # 卡 $GPU_L：large-1、small-1、large-2、small-2"
  cmd "python3 launch/launch.py models-heat.yaml    # 卡 $GPU_R：同樣 4 個模型"
  cmd "python3 -m router --policy naive --usable-gib 22 --overhead-gib 0.5 --ttft-slo-s 2"
  cmd "python3 -m router --policy heat --heat-threshold 0.5 --usable-gib 22 --overhead-gib 0.5 --ttft-slo-s 2"
  sleep "$TITLE_S"

  if [ "$COLD" = 1 ] && [ "$FAKE" != 1 ]; then cold_start; fi

  echo
  echo "${B}二、還原原實驗的起跑點${R}"
  note "原實驗 4 倍速開始時，左邊醒著 large-2，右邊醒著 large-2、small-2。送一個很小的請求把它們叫醒"
  local m
  for m in "naive large-2" "heat large-2" "heat small-2"; do
    set -- $m
    local rp=$([ $1 = naive ] && echo $ROUTER_L || echo $ROUTER_R)
    cmd "curl localhost:$rp/v1/chat/completions -d '{\"model\": \"$2\", \"max_tokens\": 1, ...}'   # $1"
    curl -sf "localhost:$rp/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\": \"$2\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}], \"max_tokens\": 1}" > /dev/null \
      || echo "  ${Y}$1 的 $2 沒有回應${R}"
  done
  $PY - "$RUN" <<'EOF2'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
cold = float((run / "cold_s").read_text()) if (run / "cold_s").exists() else None
for side, label in (("naive", "左邊"), ("heat", "右邊")):
    for line in (run / side / "router/events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["event"] == "wake" and e.get("ok") and e["model"] == "large-2":
            extra = f"，從零開要 {cold:.1f} 秒，快 {cold / e['seconds']:.0f} 倍" if cold else ""
            print(f"  \033[1m{label} large-2（7B）叫醒花 {e['seconds']:.2f} 秒{extra}\033[0m")
            break
EOF2

  echo
  echo "${B}三、同一份真實流量同時送進兩邊${R}"
  for side in naive heat; do
    cmd "python3 -m replay --trace trace.jsonl --time-scale $SCALE --ignore-eos --max-inflight 1024 --timeout-s 300   # $side"
  done
  sleep 3

  local t0
  t0=$(calc "$(now) + $COUNTDOWN")
  echo "$t0" > "$RUN/traffic_start"
  for side in naive heat; do
    ( sleep "$(calc "$t0 - $(now)")"
      cd "$CODE" && $PY -m replay --trace "$RUN/trace.jsonl" --endpoints "$RUN/$side/router/endpoints.json" \
        --out-dir "$RUN/$side/replay" --time-scale $SCALE --ignore-eos --max-inflight 1024 --timeout-s 300 \
        > "$RUN/$side/replay.log" 2>&1
      touch "$RUN/$side/replay.done" ) &
  done
  if [ "$FAKE" = 1 ]; then $PY "$DEMO/live.py" "$RUN" --fake; else $PY "$DEMO/live.py" "$RUN"; fi
  wait
}

case "${1:-}" in
  job) job ;;
  show) show ;;
  stop) touch "$RUN/stop"; echo "已通知 job 收工" ;;
  reset) rm -f "$RUN/ready"; touch "$RUN/reset"; echo "等 job 重置（重開 router、模型都叫去睡）"
         for _ in $(seq 120); do [ -f "$RUN/ready" ] && { echo "重置好了，可以再跑 show"; exit 0; }; sleep 1; done
         echo "等太久，看 job 的輸出"; exit 1 ;;
  *) echo "用法：bash demo/demo.sh job|show|reset|stop"; exit 2 ;;
esac
