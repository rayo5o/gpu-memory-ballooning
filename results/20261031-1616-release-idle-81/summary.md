# release-idle

由 GPU4 自動執行（issue #81），狀態：完成（job 狀態見 job.txt，結果檢查見 check.txt）。下面三段由認領的人補完，各 3 行以內。

## 做了什麼

一張 RTX 5090 跑 Qwen2.5-1.5B（kvcached 開啟），每輪兩波壓測各 400 個請求。用 vLLM worker 擴充直接讀 PyTorch 留著的記憶體，
release 組在閒置 30 秒時叫 PyTorch 還回去（`empty_cache`），control 組同時間只記錄不還；兩組各 3 輪、順序交錯。

## 結果

壓測後 PyTorch 留著 17.4 到 18.3 GB，其中真的在用只有 3.2 GB；kvcached 管不到的部分（18.4 到 19.3 GB）幾乎全是它。
release 呼叫 0.2 到 0.4 秒，總用量從 19.5 到 20.5 GB 降到 5.5 GB（壓測前 4.6 GB），control 一直停在原處。
第二波平均 TTFT：release 850 到 867 ms、control 823 到 872 ms，看不出差別；TPOT 兩組都是 26.5 到 27.0 ms。

## 代表什麼

#9 留著不還的約 14 GB 確認是 PyTorch 快取配置器，不必休眠模型，閒置時呼叫一次就能還，比實驗前預測的 9 GB 降得更多。
重新借記憶體的成本在這個負載下量不出來，所以「閒置自動還」幾乎沒有代價；只測了 1.5B 一種模型和一種壓測強度。
