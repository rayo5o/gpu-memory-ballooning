#!/usr/bin/env bash
# repo 建好後在根目錄執行一次：bash tools/setup-labels.sh
set -e
gh label create gpu           --color B60205 --description "要親手在 GPU4 操作" --force
gh label create needs-gpu-run --color D93F0B --description "貼上後 GPU4 自動執行實驗" --force
gh label create no-gpu        --color 0E8A16 --description "筆電就能做" --force
gh label create blocked       --color 000000 --description "要等前置任務完成" --force
gh label create experiment    --color 1D76DB --description "會產生實驗數據" --force
gh label create presentation  --color 5319E7 --description "報告與投影片" --force
gh label create process       --color FBCA04 --description "流程回饋" --force
gh label create gpu-done      --color 0E8A16 --description "GPU4 實驗已完成" --force
gh label create gpu-failed    --color B60205 --description "GPU4 實驗失敗" --force
gh label create 區塊:流量      --color C2E0C6 --description "報告前大家再選要負責講哪一塊" --force
gh label create 區塊:排程      --color BFD4F2 --description "報告前大家再選要負責講哪一塊" --force
gh label create 區塊:實驗      --color FEF2C0 --description "報告前大家再選要負責講哪一塊" --force
gh label create 區塊:模擬與延伸 --color D4C5F9 --description "報告前大家再選要負責講哪一塊" --force
gh label create 區塊:報告      --color F9D0C4 --description "報告前大家再選要負責講哪一塊" --force
