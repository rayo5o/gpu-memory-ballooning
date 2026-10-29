#!/usr/bin/env bash
# 合併 PR 的唯一入口：CI 全部通過才合併，沒過就拒絕並列出原因。
# 用法：bash tools/merge.sh <PR 編號>
#
# 合併方式是 fast-forward：把已經通過 CI 的那筆 commit 原封不動推上 main，不讓 GitHub 重寫 commit。
# GitHub 在伺服器上合併（不管哪種模式）都會把作者或提交者記成個人頁面的顯示名稱，
# 這樣做才能讓歷史裡只出現 GitHub 帳號名。
set -euo pipefail
pr=${1:?用法：bash tools/merge.sh <PR 編號>}
repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner)

checks=$(gh pr checks "$pr" --json name,bucket --jq '.[] | "\(.bucket) \(.name)"' 2>/dev/null || true)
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
