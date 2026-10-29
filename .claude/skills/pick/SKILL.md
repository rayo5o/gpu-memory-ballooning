---
name: pick
description: 幫成員從任務池挑一個任務並認領。成員說「我要做什麼」「有什麼可以做」「接一個任務」時使用。
---

照 `AGENTS.md` 第 3 節執行。

0. 確認作者設定：這個 clone 的 `git config user.name` 要等於 `gh api user --jq .login`，不同就設成它。
   `user.email` 問成員要用哪個綁在 GitHub 上的 email。不用改 GitHub 顯示名稱
1. 確認成員有沒有 GPU4 帳號。先看 `.claude/local/profile.md`，沒有就問一次並記在那裡（不進 repo）
2. 列出可認領的任務：`gh issue list --state open --search "no:assignee -label:blocked -label:process"`。
   沒有 GPU4 帳號的人排除 `gpu` 標籤
3. 挑 3 個最適合的給成員選，每個用一兩句白話說明：要做什麼、做完對專題有什麼用、大概要多久。
   優先推薦其他任務在等它的（解開 `blocked` 的）
4. 成員選定後：`gh issue edit <編號> --add-assignee @me`，再開分支 `git switch -c <編號>-<簡短英文名>`
5. 確認成員手上沒有超過 2 張已認領的 issue。超過就先問要不要放掉一張
6. 用白話講一次這個任務的第一步，然後開始做
