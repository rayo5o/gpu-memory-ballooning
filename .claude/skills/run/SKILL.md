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
6. 合併後用「跑實驗」表單的欄位開 issue。內文先存成檔案 `body.md`（每個欄位是「### 欄位名稱」、空一行、內容，欄位之間空一行）：
   實驗腳本 `experiments/<名稱>/run.sbatch`、對照組、每種設定跑幾次、預估用量、怎麼判斷跑成功、對應的任務 issue `#<編號>`、
   補跑哪一張（補跑失敗的跑實驗 issue 才填 #編號，可以填多個；否則填 `_No response_`）。
   「每種設定跑幾次」一定以數字開頭（例如「3 次」），補充說明放在後面。
   開之前先用 GPU4 同一支解析程式檢查：`BODY="$(cat body.md)" python3 tools/gpu_job.py`。印出 `script=` 才算通過，印出「錯誤：」就改內文再檢查，不要開 issue。
   通過後才開：`gh issue create --title "[跑實驗] <名稱>" --label needs-gpu-run --label experiment --body-file body.md`
7. 開好後等約 1 分鐘看一次留言，確認 GPU4 回了「已在 GPU4 送出 Slurm job」才告訴成員已送出；回的是「沒有送出 job」就照原因改好，
   拿掉 `gpu-failed` 再貼回 `needs-gpu-run`。確認送出後告訴成員：結果會出現在那張 issue 的留言，以及一個新的 PR。然後結束這一回合，不要一直查狀態
8. 結果回來後，先看留言裡的 `check.py` 結果。沒通過就照實寫進 `summary.md`，不勾任務的完成條件，問成員要不要補跑。
   通過才幫成員讀結果、補完 `summary.md` 的三段白話摘要，再合併 PR
