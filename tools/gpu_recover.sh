#!/usr/bin/env bash
# 接手原本的 workflow 已經死掉、但 Slurm job 已經跑完的實驗：跑 check.py、開結果 PR、回報到 issue。
# 給 .github/workflows/gpu-recover.yml 用（定時執行）。
# 起因：#196 的 job 正常跑完，但 runner 在等待中被系統強制關掉，結果一直沒有開成 PR。
#
# 待辦清單是 tools/gpu_run.sh 寫在 $JOBS_DIR/pending/ 的 <結果目錄名稱>.env，tools/gpu_publish.sh 開成 PR 後移到 done/。
# 環境變數：GH_TOKEN、GITHUB_REPOSITORY；DRY_RUN=1 只印出判斷、不做任何事（測試用）
set -uo pipefail  # 不用 -e：一張失敗不影響其他張
jobs_dir=${JOBS_DIR:-/work/ray/vt-final/gpu-jobs}
repo=${GITHUB_REPOSITORY:-rayo5o/gpu-memory-ballooning}
here=$(cd "$(dirname "$0")" && pwd)
max_tries=3
export JOBS_DIR=$jobs_dir

finish() {  # 把一張待辦移到 done/ 或 stuck/，附上原因
  local f=$1 dest=$2 why=$3
  echo "  → $dest：$why"
  [ "${DRY_RUN:-}" = 1 ] && return 0
  mkdir -p "$jobs_dir/$dest"
  echo "# $(date -u +%FT%TZ) $why" >> "$f"
  mv "$f" "$jobs_dir/$dest/"
  rm -f "${f%.env}.tries"
}

handle() {
  local f=$1 jobid="" script="" name="" result_dir="" issue="" run_id="" run="沒有 workflow 紀錄" k v
  while IFS='=' read -r k v; do
    case $k in jobid) jobid=$v ;; script) script=$v ;; name) name=$v ;;
      result_dir) result_dir=$v ;; issue) issue=$v ;; run_id) run_id=$v ;; esac
  done < "$f"
  echo "$(basename "$f")：job ${jobid:-?}，issue #${issue:-無}，workflow ${run_id:-無}"

  # 欄位都是 gpu_run.sh 寫的，格式不對代表檔案壞了，不要拿來組指令
  if ! [[ $jobid =~ ^[0-9]+$ && $issue =~ ^[0-9]*$ && $run_id =~ ^[0-9]*$ && $name =~ ^[A-Za-z0-9_-]+$
          && $script == "experiments/$name/run.sbatch" && $result_dir =~ ^results/[A-Za-z0-9_-]+$ ]]; then
    finish "$f" stuck "內容格式不對，沒有處理"; return
  fi
  if squeue -h -j "$jobid" 2>/dev/null | grep -q .; then echo "  Slurm job 還在跑，下次再看"; return; fi

  if [ -n "$run_id" ]; then
    if ! run=$(gh api "repos/$repo/actions/runs/$run_id" --jq '.status + " " + (.conclusion // "")'); then
      echo "  查不到 workflow 狀態，下次再看"; return
    fi
    case $run in
      completed\ cancelled) finish "$f" done "原本的 workflow 被取消，照原本的規則不發佈結果"; return ;;
      completed\ success) finish "$f" done "原本的 workflow 已經成功發佈"; return ;;
      completed\ *) ;;  # 失敗（例如 runner 被關掉、逾時）：由這裡接手
      *) echo "  原本的 workflow 還沒結束（$run），交給它處理"; return ;;
    esac
  fi

  local tries_file="${f%.env}.tries" tries
  tries=$(cat "$tries_file" 2>/dev/null || echo 0)
  if [ "$tries" -ge "$max_tries" ]; then
    finish "$f" stuck "接手 $max_tries 次都沒開成 PR，結果留在 $jobs_dir/data/$(basename "$result_dir")"
    [ "${DRY_RUN:-}" != 1 ] && [ -n "$issue" ] && gh issue comment "$issue" --body "GPU4 自動接手開結果 PR 失敗 $max_tries 次，已停止重試。結果還在 GPU4 的 \`$jobs_dir/data/$(basename "$result_dir")\`，請維護者處理。" >/dev/null
    return
  fi
  echo "  原本的 workflow 中斷了（$run），接手第 $((tries + 1)) 次"
  [ "${DRY_RUN:-}" = 1 ] && return 0
  echo $((tries + 1)) > "$tries_file"

  [ -n "$issue" ] && gh issue comment "$issue" --body "原本等 Slurm job \`$jobid\` 的流程中途中斷了（例如 GPU4 上的 runner 被關掉）。job 已經結束，由補救流程接手跑結果檢查並開 PR。" >/dev/null
  local state=failure
  bash "$here/gpu_wait.sh" "$jobid" "$script" "$result_dir" && state=success
  JOB_STATE=$state ISSUE=$issue bash "$here/gpu_publish.sh" "$name" "$result_dir" || echo "  開 PR 失敗，下次再試"
}

shopt -s nullglob
files=("$jobs_dir"/pending/*.env)
[ ${#files[@]} -eq 0 ] && { echo "沒有待處理的 job"; exit 0; }
for f in "${files[@]}"; do (handle "$f"); done
