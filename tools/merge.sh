#!/usr/bin/env bash
# 合併 PR 的唯一入口：CI 全部通過才合併，沒過就拒絕並列出原因。
# 用法：bash tools/merge.sh <PR 編號>
set -euo pipefail
pr=${1:?用法：bash tools/merge.sh <PR 編號>}

# 作者名稱統一用 GitHub 帳號名，不用個人頁面的顯示名稱。
# 用 rebase 合併：commit 原封不動接上 main，作者就是本機 git 設定的名字，GitHub 不另外產生合併 commit
login=$(gh api user --jq .login)
if [ "$(git config user.name || true)" != "$login" ]; then
  echo "不能合併：這個資料夾的 git 名字是「$(git config user.name || true)」，要跟 GitHub 帳號名一樣。執行："
  echo "  git config user.name $login"
  exit 1
fi

checks=$(gh pr checks "$pr" --json name,bucket --jq '.[] | "\(.bucket) \(.name)"' 2>/dev/null || true)
if [ -z "$checks" ]; then
  echo "不能合併：PR #$pr 還沒有 CI 結果。等 CI 跑完再試。"
  echo "如果是 GPU4 開的結果 PR，補完 summary.md 再 push 一次，CI 才會跑。"
  exit 1
fi
pending=$(echo "$checks" | grep '^pending ' || true)
failed=$(echo "$checks" | grep -vE '^(pass|skipping|pending) ' || true)
if [ -n "$failed" ]; then
  echo "不能合併：PR #$pr 的 CI 沒過。"
  echo "$failed"
  echo "用 gh pr checks $pr 看細節，修好再推。"
  exit 1
fi
if [ -n "$pending" ]; then
  echo "不能合併：PR #$pr 的 CI 還在跑，等它跑完再試。"
  exit 1
fi
gh pr merge "$pr" --rebase --delete-branch
