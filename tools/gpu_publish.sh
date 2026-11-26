#!/usr/bin/env bash
# 把實驗結果開成 PR，並回報到 issue。給 .github/workflows/gpu.yml 用。
# 用法：bash tools/gpu_publish.sh <實驗名稱> <結果目錄>
# 環境變數：JOB_STATE（上一步的結果 success / failure）、ISSUE、GH_TOKEN
set -euo pipefail
name=$1
result_dir=$2
issue=${ISSUE:-}
big_dir=${BIG_DIR:-/work/ray/vt-final/big-results}

# runner 沒有 git 身分。用環境變數給，不寫進任何設定檔
export GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0=user.name GIT_CONFIG_VALUE_0=gpu4-runner
export GIT_CONFIG_KEY_1=user.email GIT_CONFIG_VALUE_1=gpu4-runner@users.noreply.github.com

if [ "${JOB_STATE:-}" = "success" ]; then status="完成"; label=gpu-done; else status="失敗"; label=gpu-failed; fi
mkdir -p "$result_dir"

# 超過 50 MB 的檔案不進 repo，搬到 GPU4 的 /work，在結果目錄留下路徑
while IFS= read -r f; do
  mkdir -p "$big_dir/$result_dir"
  mv "$f" "$big_dir/$result_dir/"
  echo "$big_dir/$result_dir/$(basename "$f")" >> "$result_dir/big_files.txt"
done < <(find "$result_dir" -type f -size +50M)

if [ ! -f "$result_dir/summary.md" ]; then
  cat > "$result_dir/summary.md" <<EOF
# $name

由 GPU4 自動執行（issue #${issue:-手動觸發}），狀態：$status（job 狀態見 job.txt，結果檢查見 check.txt）。下面三段由認領的人補完，各 3 行以內。

## 做了什麼

（待補）

## 結果

（待補）

## 代表什麼

（待補）
EOF
fi

branch="gpu/${issue:-manual}-$name-$(date +%Y%m%d%H%M%S)"
# 從最新的 main 開分支，不是從實驗開始時的版本。實驗期間 main 可能改過（例如改了 workflow），
# 從舊版開分支會被 GitHub 當成「改回舊設定」而拒絕推送。結果目錄沒有進 git，切換分支時會保留
git fetch -q origin main
git checkout -q -b "$branch" origin/main
git add "$result_dir"
git commit -q -m "實驗結果：$name（$status）" -m "issue #${issue:-手動觸發}"
git push -q origin "$branch"

closes=""
[ -n "$issue" ] && closes="Closes #$issue"
if ! pr_url=$(gh pr create --base main --head "$branch" \
  --title "實驗結果：$name（$status）" \
  --body "GPU4 自動執行的結果，放在 \`$result_dir\`。合併前請補完 \`summary.md\` 的白話摘要。

$closes"); then
  # PR 開不出來就把剛推的分支刪掉，不留下沒有 PR 的孤兒分支
  git push -q origin --delete "$branch" || true
  echo "錯誤：開結果 PR 失敗，已刪除分支 $branch" >&2
  exit 1
fi

# PR 一開成就把 tools/gpu_run.sh 記的待辦標成完成，tools/gpu_recover.sh 才不會再開一次。
# 暫存的結果已經在 PR 裡（大檔在 $big_dir），可以刪掉
jobs_dir=${JOBS_DIR:-/work/ray/vt-final/gpu-jobs}
base=$(basename "$result_dir")
if [ -f "$jobs_dir/pending/$base.env" ]; then
  mkdir -p "$jobs_dir/done"
  mv "$jobs_dir/pending/$base.env" "$jobs_dir/done/"
  rm -rf "${jobs_dir:?}/data/$base"
fi

if [ -n "$issue" ]; then
  log=$(ls "$result_dir"/slurm-*.out 2>/dev/null | head -1 || true)
  tail_txt="（沒有 Slurm 輸出檔）"
  [ -n "$log" ] && tail_txt=$(tail -n 20 "$log")
  check_txt=$(cat "$result_dir/check.txt" 2>/dev/null || echo "（沒有 check.txt）")
  gh issue comment "$issue" --body "實驗$status。結果的 PR：$pr_url

Slurm job 狀態：\`$(cat "$result_dir/job.txt" 2>/dev/null)\`。結果檢查（check.py）：

\`\`\`
$check_txt
\`\`\`

Slurm 輸出的最後 20 行：

\`\`\`
$tail_txt
\`\`\`"
  gh issue edit "$issue" --remove-label needs-gpu-run --add-label "$label" >/dev/null
fi
echo "PR：$pr_url"
