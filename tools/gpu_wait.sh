#!/usr/bin/env bash
# 等 Slurm job 結束，把結果從 $JOBS_DIR/data/ 複製回 repo 的結果目錄，再跑實驗自己的 check.py。
# 給 tools/gpu_run.sh（正常流程）和 tools/gpu_recover.sh（接手流程）用。
# 用法：bash tools/gpu_wait.sh <job 編號> <腳本路徑> <結果目錄>
# 結束碼：job 是 COMPLETED 且 check.py 通過才是 0
set -euo pipefail
jobid=$1
script=$2
result_dir=$3
jobs_dir=${JOBS_DIR:-/work/ray/vt-final/gpu-jobs}
data="$jobs_dir/data/$(basename "$result_dir")"

# 每分鐘看一次 job 還在不在佇列裡，離開後用 sacct 查結束狀態
while squeue -h -j "$jobid" 2>/dev/null | grep -q .; do sleep 60; done
state=$(sacct -n -X -j "$jobid" -o State 2>/dev/null | head -1 | tr -d ' ' || true)
echo "job $jobid 結束，狀態：${state:-未知}"

mkdir -p "$result_dir"
[ -d "$data" ] && cp -a "$data/." "$result_dir/"
echo "$jobid ${state:-UNKNOWN}" > "$result_dir/job.txt"

# job 正常結束不代表數據對（例如壓測工具有請求失敗也回報成功），所以再跑實驗自己的 check.py。
# 兩個都過才算完成；檢查結果存在 check.txt，會貼到 issue 留言
check_ok=0
python3 "$(dirname "$script")/check.py" "$result_dir" > "$result_dir/check.txt" 2>&1 && check_ok=1
echo "check.py：$(tail -1 "$result_dir/check.txt")"
[ "${state:-}" = "COMPLETED" ] && [ "$check_ok" = 1 ]
