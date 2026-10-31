# replay-smoke

執行單 [#90](https://github.com/rayo5o/gpu-memory-ballooning/issues/90)，對應任務 [#12](https://github.com/rayo5o/gpu-memory-ballooning/issues/12)。Slurm job `1515` 正常完成，`check.py` 通過；結果取回後在筆電重新檢查亦通過。

## 做了什麼

用同一份六筆合成流量，對假伺服器與真實模型各重播三輪，直接執行既有 `python -m replay`。
真實組在一張 RTX 5090 上同時提供 Qwen2.5 的 0.5B、1.5B 模型；每個 endpoint 都核對模型身分與服務存活。

## 結果

兩組各十八筆請求全部成功，兩個模型各收到九筆；沒有遺失、重複、錯路由或客戶端過載，完整性與來源摘要均通過。
真實組共產生 576 個 token，十八筆都有 TTFT 與 TPOT：首段文字延遲範圍為 23.1–323.6 毫秒，後續每 token 平均延遲範圍為 8.54–10.45 毫秒，均為客戶端觀測。

## 代表什麼

#12 的假伺服器與 GPU 真實模型功能驗收已具備完整證據；逐筆紀錄、三輪摘要、執行 commit 與模型 revision 均保留。
這是短流量功能驗收，不能用來宣稱 kvcached 或論文排程器的效能提升；正式流量、負載與排程比較仍由主實驗處理。

使用方法與獨立檢查條件見 [replay-smoke 說明](../../experiments/replay-smoke/README.md)；硬體、driver、套件版本與權重 revision 見 [gpu/run.json](gpu/run.json)，逐筆結果見各 backend 的 `round-1` 至 `round-3` 子目錄。
