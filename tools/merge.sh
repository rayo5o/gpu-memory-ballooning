#!/usr/bin/env bash
# 合併 PR 的唯一入口：CI 全部通過才合併，沒過就拒絕並列出原因。
# 用法：bash tools/merge.sh <PR 編號>
#
# 合併方式是 fast-forward：把已經通過 CI 的那筆 commit 原封不動推上 main，不讓 GitHub 重寫 commit。
# GitHub 在伺服器上合併（不管哪種模式）都會把作者或提交者記成個人頁面的顯示名稱，
# 這樣做才能讓歷史裡只出現 GitHub 帳號名。
# 合併前會在每個 commit 訊息第一行補上「 (#PR 編號)」，從歷史就查得到每筆 commit 來自哪個 PR。
set -euo pipefail
pr=${1:?用法：bash tools/merge.sh <PR 編號>}
repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner)

# merge-gate 由本腳本最後才標記，這裡先排除，不然永遠是「還在等」
checks=$(gh pr checks "$pr" --json name,bucket --jq '.[] | select(.name != "merge-gate") | "\(.bucket) \(.name)"' 2>/dev/null || true)
if [ -z "$checks" ]; then
  echo "不能合併：PR #$pr 還沒有 CI 結果。等 CI 跑完再試。"
  echo "如果是 GPU4 開的結果 PR，補完 summary.md 再 push 一次，CI 才會跑。"
  exit 1
fi
if echo "$checks" | grep -q '^pending '; then
  echo "不能合併：PR #$pr 的 CI 還在跑，等它跑完再試。"
  exit 1
fi
failed=$(echo "$checks" | grep -vE '^(pass|skipping) ' || true)
if [ -n "$failed" ]; then
  echo "不能合併：PR #$pr 的 CI 沒過。"
  echo "$failed"
  echo "用 gh pr checks $pr 看細節，修好再推。"
  exit 1
fi

# CI 的結果可能是描述改過之前跑的，合併前再讀一次目前的描述。
# Windows 上的 python3 可能是商店的空捷徑，所以挑第一個真的能執行的
py=$(for c in python3 python py; do "$c" -c '' >/dev/null 2>&1 && echo "$c" && break; done || true)
if [ -z "$py" ]; then
  echo "不能合併：找不到能執行的 Python，沒辦法檢查 PR 描述。"
  exit 1
fi
if ! body_check=$(gh pr view "$pr" --json body --jq .body | "$py" tools/check_repo.py --pr-body); then
  echo "不能合併：PR #$pr 的描述沒通過檢查。"
  echo "$body_check"
  echo "到 PR 頁面編輯描述，修好再合併。"
  exit 1
fi

# PR 用 Closes 連到的 issue，合併後會自動關閉，所以完成條件要先勾完
unchecked=$(for n in $(gh pr view "$pr" --json closingIssuesReferences --jq '.closingIssuesReferences[].number'); do
  gh issue view "$n" --json body --jq .body | grep -E '^\s*- \[ \] ' | sed -E "s/^\s*- \[ \] /  #$n：/"
done || true)
if [ -n "$unchecked" ]; then
  echo "不能合併：這個 PR 會關閉的 issue 還有完成條件沒勾。"
  echo "$unchecked"
  echo "確認做到後到 issue 頁面勾起來再合併。還沒全部做到的話，PR 改寫 Refs #<編號>，不要寫 Closes。"
  exit 1
fi

# 會關閉的任務底下，跑實驗的結果要全部回來、合併、而且沒有失敗（見 tools/task_gate.py）
gate=$(for n in $(gh pr view "$pr" --json closingIssuesReferences --jq '.closingIssuesReferences[].number'); do
  "$py" tools/task_gate.py "$n"
done || true)
if [ -n "$gate" ]; then
  echo "不能合併：這個 PR 會關閉的任務，實驗結果還不完整。"
  echo "$gate"
  echo "結果到齊再合併。還沒到齊的話，PR 改寫 Refs #<編號>，不要寫 Closes。"
  exit 1
fi

head=$(gh pr view "$pr" --json headRefOid --jq .headRefOid)
branch=$(gh pr view "$pr" --json headRefName --jq .headRefName)
git fetch -q origin main "$branch"

if ! git merge-base --is-ancestor origin/main "$head"; then
  echo "不能合併：分支 $branch 落後 main（有別人先合併了）。執行："
  echo "  git switch $branch && git rebase origin/main && git push --force-with-lease"
  echo "等 CI 重新跑完再合併。"
  exit 1
fi

# 作者和提交者都必須是 repo 成員的 GitHub 帳號名（GPU4 的自動執行程式例外）
allowed=$(gh api "repos/$repo/collaborators" --jq '.[].login'; echo gpu4-runner)
bad=$(git log --format='%h %an %cn' "origin/main..$head" | while read -r sha an cn; do
  for name in "$an" "$cn"; do
    echo "$allowed" | grep -qxF "$name" || echo "$sha 的作者或提交者是「$name」"
  done
done | sort -u)
if [ -n "$bad" ]; then
  echo "不能合併：有 commit 的名字不是 GitHub 帳號名。"
  echo "$bad"
  echo "執行 git config user.name <你的 GitHub 帳號名>，再用 git rebase origin/main --exec 'git commit --amend --no-edit --reset-author' 重新提交，推上去等 CI。"
  exit 1
fi

# 補 PR 編號會產生新的 commit，提交者是執行本腳本的人，所以也要是帳號名
me=$(git config user.name || true)
if ! echo "$allowed" | grep -qxF "$me"; then
  echo "不能合併：本機 git 的 user.name 是「$me」，不是 GitHub 帳號名。"
  echo "執行 git config user.name <你的 GitHub 帳號名> 再試。"
  exit 1
fi
if [ -n "$(git rev-list --merges "origin/main..$head")" ]; then
  echo "不能合併：分支 $branch 裡有 merge commit。執行："
  echo "  git switch $branch && git rebase origin/main && git push --force-with-lease"
  exit 1
fi

# 第一行還沒有 PR 編號的 commit 就重新提交一次，作者、作者時間和內容都不變，只改訊息。
# 新 commit 推回分支，等 CI 對它通過才快轉 main，main 上仍然只有通過 CI 的 commit
missing=$(git log --format=%s "origin/main..$head" | grep -v "(#$pr)\$" || true)
if [ -n "$missing" ]; then
  tip=$(git rev-parse origin/main)
  for c in $(git rev-list --reverse "origin/main..$head"); do
    msg=$(git log -1 --format=%B "$c")
    subject=$(printf '%s\n' "$msg" | sed -n 1p)
    case "$subject" in
      *"(#$pr)") ;;
      *) msg=$(printf '%s (#%s)\n%s' "$subject" "$pr" "$(printf '%s\n' "$msg" | tail -n +2)") ;;
    esac
    tip=$(GIT_AUTHOR_NAME=$(git log -1 --format=%an "$c") \
          GIT_AUTHOR_EMAIL=$(git log -1 --format=%ae "$c") \
          GIT_AUTHOR_DATE=$(git log -1 --format=%ad --date=raw "$c") \
          git commit-tree "$c^{tree}" -p "$tip" -m "$msg")
  done
  git push -q --force-with-lease="$branch:$head" origin "$tip:refs/heads/$branch"
  echo "已在 commit 訊息補上 PR 編號，等 CI 對新的 commit 跑完（最多等 10 分鐘）..."
  state=pending
  for _ in $(seq 60); do
    sleep 10
    state=$(gh api "repos/$repo/commits/$tip/check-runs" --jq '
      [.check_runs[] | select(.name == "repo-checks")]
      | if length == 0 or any(.status != "completed") then "pending"
        elif all(.conclusion == "success") then "success" else "failure" end')
    [ "$state" = pending ] || break
  done
  if [ "$state" != success ]; then
    [ "$state" = pending ] && echo "不能合併：CI 等了 10 分鐘還沒跑完，晚點再執行一次 bash tools/merge.sh $pr。" \
                           || echo "不能合併：補上 PR 編號後 CI 沒過。用 gh pr checks $pr 看細節。"
    exit 1
  fi
  head=$tip
fi

# main 的保護規則要求 merge-gate 通過，而只有本腳本會標記它。
# 網頁上的合併按鈕因此一直停在「等待 merge-gate」，按不下去，所有合併都得經過上面的檢查
gh api -X POST "repos/$repo/statuses/$head" -f state=success -f context=merge-gate \
  -f description="已通過 tools/merge.sh 的檢查" >/dev/null
git push -q origin "$head:refs/heads/main"
git push -q origin --delete "$branch" 2>/dev/null || true
echo "已合併 PR #$pr（fast-forward 到 $head）。"

# 清分支，不讓用過的分支越疊越多：
# 1. 這次合併的本機分支
# 2. 遠端上「PR 已合併或關閉、而且沒有進行中 PR」的分支（例如關 PR 時忘了刪）
# 還沒開 PR 的分支不動，那可能是有人正在做的工作
if [ "$(git branch --show-current)" = "$branch" ]; then git switch -q main && git pull -q --ff-only || true; fi
git branch -D "$branch" >/dev/null 2>&1 || true
git fetch -q --prune origin
for b in $(git branch -r --format='%(refname:lstrip=3)' | grep -vxE 'main|HEAD'); do
  states=$(gh pr list --state all --head "$b" --json state --jq '[.[].state] | join(" ")')
  if [ -n "$states" ] && ! echo "$states" | grep -q OPEN; then
    git push -q origin --delete "$b" 2>/dev/null && echo "已清掉用完的分支 $b"
  fi
done
