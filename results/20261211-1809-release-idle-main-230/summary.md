# release-idle-main

由 GPU4 自動執行（issue #230），狀態：完成（job 狀態見 job.txt，結果檢查見 check.txt）。

## 做了什麼

把 #78 的 release-idle 原封不動重跑一次，只把 kvcached 從 0.1.6 換成上游 main（commit `6e6fd07`，2026-12-11），`kvcached.txt` 確認載入的是 main。
一張 RTX 5090、Qwen2.5-1.5B，每輪兩波壓測各 400 個請求；release 組閒置 30 秒時叫 PyTorch `empty_cache`，control 組不還，各 3 輪交錯。
事先定的推翻條件：control 閒置時自己降到 10 GiB 以下，或 release 還完後仍高於 9 GiB，任一發生就代表 0.1.6 的發現在 main 上不成立。

## 結果

壓測後 PyTorch 留著 17.4 GiB，真的在用只有 3.2 GiB；control 三輪都停在 19.6 GiB 直到結束，沒有自己還。
release 呼叫 0.27 到 0.34 秒，總用量降到 5.4 到 5.6 GiB（壓測前 4.6 GiB），兩個推翻條件都沒發生；數字和 0.1.6（#81）幾乎一樣。
第二波平均 TTFT：release 908 到 956 ms、control 839 到 972 ms，看不出差別；6 輪共 4,800 個請求全部成功。

## 代表什麼

kvcached main 仍然不會處理 PyTorch 快取留著的約 14 GiB，閒置時呼叫一次 `empty_cache` 一樣能還，所以要給上游的 issue 可以寫「main 上也成立」。
只測了 main 的一個 commit、1.5B 一種模型和一種壓測強度。
