# memory-release

由 GPU4 自動執行（issue #73），狀態：完成（job 狀態見 job.txt，結果檢查見 check.txt）。完整說明見 [docs/記憶體歸還調查.md](../../docs/記憶體歸還調查.md)。

## 做了什麼

一張 RTX 5090 開一個 Qwen2.5-1.5B（開 kvcached），壓測 400 個請求後閒置 5 分鐘，每 0.5 秒記 nvidia-smi 總用量和 kvcached 自己回報的用量。
比較三種設定：預設（對照組）、關掉預先配置的備用頁（noprealloc）、不保留用完的快取區塊（nocache），各跑 3 輪。

## 結果

三種設定都一樣：kvcached 拿的部分在壓測結束後 5 秒內就從約 8.5 GB 降到 0.6 到 1.3 GB，但 kvcached 管不到的部分從 4.3 GB 漲到 18.4 到 19.3 GB，閒置 5 分鐘一點都沒降。
預設設定閒置 5 分鐘後總共還有 19.7 到 20.5 GB，比壓測前多約 15 GB；改兩個參數只再省下約 0.6 GB。

## 代表什麼

還不回去的記憶體幾乎都不在 kvcached 手上，而是 kvcached 以外的部分（最可能是 PyTorch 留著壓測尖峰時借的計算空間），所以調 kvcached 參數解決不了。
這支持「是 PyTorch 留著」的預期；要真正把記憶體還出來，得從 vLLM / PyTorch 那邊處理，例如讓模型休眠或限制一次處理的量。
