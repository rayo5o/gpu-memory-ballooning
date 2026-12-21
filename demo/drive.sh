#!/bin/bash
# 錄影時的「手」：在 tmux session 裡一個字一個字打指令，畫面上的輸出全是真的 bash 產生的。
# 用法（在 GPU4 登入節點）：bash demo/drive.sh <job 編號>
#   先開好 session：tmux new-session -d -s vtdemo -x 160 -y 45 "bash --rcfile demo/bashrc"
# 順序：srun 加入 demo job → nvidia-smi 看到兩張卡 → bash demo/demo.sh show → 等結果畫面停一下 → 結束
set -euo pipefail
JOB=${1:?要給 job 編號}
S=vtdemo
RUN=/work/ray/vt-demo/demo/run-$JOB
HOLD_S=${HOLD_S:-15}  # 結果畫面停留幾秒

type_cmd() {  # 一個字一個字打，再按 Enter
  local s=$1 i
  for ((i = 0; i < ${#s}; i++)); do
    tmux send-keys -t $S -l -- "${s:i:1}"
    sleep 0.035
  done
  sleep 0.4
  tmux send-keys -t $S Enter
}

[ -f "$RUN/ready" ] || { echo "demo job 還沒準備好：$RUN/ready 不存在"; exit 1; }
tmux send-keys -t $S C-l   # 清畫面
sleep 2
type_cmd "srun --jobid=$JOB --overlap --pty bash --rcfile demo/bashrc"
sleep 4
type_cmd "nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv"
sleep 6
type_cmd "bash demo/demo.sh show"
# 等兩邊流量都跑完、結果畫面出來
until [ -f "$RUN/naive/replay.done" ] && [ -f "$RUN/heat/replay.done" ]; do sleep 1; done
sleep $((HOLD_S + 3))
echo "錄影段落結束"
