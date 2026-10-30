#!/usr/bin/env bash
# 在 GPU4 上送出實驗的 Slurm job，等它跑完。給 .github/workflows/gpu.yml 用。
# 用法：bash tools/gpu_run.sh <腳本路徑> <結果目錄>
set -euo pipefail
script=$1
result_dir=$2
mkdir -p "$result_dir"

note() {
  [ -z "${ISSUE:-}" ] && return 0
  gh issue comment "$ISSUE" --body "$1" >/dev/null || echo "警告：無法在 issue #$ISSUE 留言，實驗照常進行" >&2
}

# GH_TOKEN 不能帶進 Slurm job：實驗腳本不需要它，也不該拿得到
jobid=$(env -u GH_TOKEN sbatch --parsable \
  --export=ALL,RESULT_DIR="$PWD/$result_dir" \
  --output="$PWD/$result_dir/slurm-%j.out" \
  "$script")
echo "已送出 Slurm job $jobid"
note "已在 GPU4 送出 Slurm job \`$jobid\`。排隊加執行完成後，結果會以 PR 回來。"

# 每分鐘看一次 job 還在不在佇列裡，離開後用 sacct 查結束狀態
while squeue -h -j "$jobid" 2>/dev/null | grep -q .; do sleep 60; done
state=$(sacct -n -X -j "$jobid" -o State 2>/dev/null | head -1 | tr -d ' ' || true)
echo "job $jobid 結束，狀態：${state:-未知}"
echo "$jobid ${state:-UNKNOWN}" > "$result_dir/job.txt"

# job 正常結束不代表數據對（例如壓測工具有請求失敗也回報成功），所以再跑實驗自己的 check.py。
# 兩個都過才算完成；檢查結果存在 check.txt，會貼到 issue 留言
check_ok=0
python3 "$(dirname "$script")/check.py" "$result_dir" > "$result_dir/check.txt" 2>&1 && check_ok=1
echo "check.py：$(tail -1 "$result_dir/check.txt")"
[ "${state:-}" = "COMPLETED" ] && [ "$check_ok" = 1 ]
