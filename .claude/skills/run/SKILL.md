---
name: run
description: 幫成員寫實驗腳本並交給 GPU4 自動執行。成員說「我要跑實驗」「幫我在 GPU 上測」「送 job」時使用。
---

照 `AGENTS.md` 第 4 節執行。

1. 問成員兩件事，不要代填：預期會看到什麼、什麼結果代表假設錯了
2. 確認有對照組，每種設定至少 3 次。沒有就提出建議
3. 從 `experiments/_template/` 複製成 `experiments/<名稱>/`，修改 `run.sbatch`，再把步驟 1 的成功條件寫進 `check.py`。
   跑 `python3 tools/check_repo.py --range "" HEAD` 確認格式
4. 估計用量（幾張卡、跑多久），用白話告訴成員，得到同意才繼續
5. 開 PR，用 `bash tools/merge.sh <PR 編號>` 合併進 `main`（GPU4 只跑 `main` 上的腳本）
6. 合併後用「跑實驗」表單開 issue：
   `gh issue create --title "[跑實驗] <名稱>" --label needs-gpu-run --label experiment --body "### 實驗腳本\n\nexperiments/<名稱>/run.sbatch\n\n### 對照組\n\n<對照組>\n\n### 每種設定跑幾次\n\n<次數>\n\n### 預估用量\n\n<用量>\n\n### 怎麼判斷跑成功\n\n<判準>\n\n### 對應的任務 issue\n\n#<編號>\n\n### 補跑哪一張\n\n<補跑失敗的跑實驗 issue 才填 #編號，否則填 _No response_>"`
7. 告訴成員：結果會出現在那張 issue 的留言，以及一個新的 PR。然後結束這一回合，不要一直查狀態
8. 結果回來後，先看留言裡的 `check.py` 結果。沒通過就照實寫進 `summary.md`，不勾任務的完成條件，問成員要不要補跑。
   通過才幫成員讀結果、補完 `summary.md` 的三段白話摘要，再合併 PR
