# kvcached-overhead-fixed40

由 GPU4 自動執行（issue #59），狀態：完成（job 狀態見 job.txt，結果檢查見 check.txt）。補跑 `results/20261030-1251-kvcached-overhead-47` 缺的部分，對應任務 #7。
圖：`ttft.png`（原結果和本次合畫，`python experiments/kvcached-overhead/plot.py <原結果資料夾> <本資料夾>` 重畫）。

## 做了什麼

原結果中 fixed 各切 45% 在每秒 40 個請求時 3 輪有 2 輪記憶體不足（OOM）。這次 fixed 改成各切 40%，同樣兩個模型同時每秒 40 個請求，跑 3 輪。
對照組是原結果同速率的 kvcached 3 輪（同一台機器、同樣模型與壓測參數）。

## 結果

3 輪 7,200 個請求全部成功，`check.py` 通過。第一個字出現的平均時間（TTFT）跟 kvcached 差不多：0.5B 5.4 秒 vs 5.8 秒，1.5B 22.4 秒 vs 21.3 秒。
之後每個字的平均間隔（TPOT）fixed 明顯較慢：0.5B 34 ms vs 24 ms，1.5B 53 ms vs 28 ms。記憶體峰值仍衝到 31.3 GB 整張卡全滿，log 有 PyTorch 配置記憶體失敗後重試成功的警告。

## 代表什麼

各切 40% 能穩定跑完，但餘裕很小，主實驗的 fixed 組可以考慮再切小一點。每秒 40 個請求時 kvcached 生成較快，因為 1.5B 能借到更多記憶體、同時處理更多請求。
合起來看：kvcached 低負載時沒有可量到的額外開銷，高負載時反而比固定切分快，這點跟預期「稍慢、速率越高差越多」相反。
