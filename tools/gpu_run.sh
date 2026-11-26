#!/usr/bin/env bash
# 在 GPU4 上送出實驗的 Slurm job，等它跑完。給 .github/workflows/gpu.yml 用。
# 用法：bash tools/gpu_run.sh <腳本路徑> <結果目錄>
#
# 結果先寫到 runner 工作目錄以外的 $JOBS_DIR/data/，跑完才複製回 <結果目錄>。原因：runner 若在等待中被關掉（#196 遇過
# 機器記憶體不足被強制關掉），下一次 checkout 會清掉工作目錄裡沒進 git 的檔案。同時在 $JOBS_DIR/pending/ 記下這個 job，
# 讓 tools/gpu_recover.sh 在原本的 workflow 死掉時接手開 PR。
set -euo pipefail
script=$1
result_dir=$2
jobs_dir=${JOBS_DIR:-/work/ray/vt-final/gpu-jobs}
base=$(basename "$result_dir")
data="$jobs_dir/data/$base"
mkdir -p "$data" "$jobs_dir/pending"

note() {
  [ -z "${ISSUE:-}" ] && return 0
  gh issue comment "$ISSUE" --body "$1" >/dev/null || echo "警告：無法在 issue #$ISSUE 留言，實驗照常進行" >&2
}

# GH_TOKEN 不能帶進 Slurm job：實驗腳本不需要它，也不該拿得到
jobid=$(env -u GH_TOKEN sbatch --parsable \
  --export=ALL,RESULT_DIR="$data" \
  --output="$data/slurm-%j.out" \
  "$script")
echo "已送出 Slurm job $jobid"

# 欄位值都來自 tools/gpu_job.py 檢查過的格式（路徑、數字），沒有空白或換行
cat > "$jobs_dir/pending/$base.env" <<EOF
jobid=$jobid
script=$script
name=$(basename "$(dirname "$script")")
result_dir=$result_dir
issue=${ISSUE:-}
run_id=${GITHUB_RUN_ID:-}
EOF
note "已在 GPU4 送出 Slurm job \`$jobid\`。排隊加執行完成後，結果會以 PR 回來。"

exec bash "$(dirname "$0")/gpu_wait.sh" "$jobid" "$script" "$result_dir"
