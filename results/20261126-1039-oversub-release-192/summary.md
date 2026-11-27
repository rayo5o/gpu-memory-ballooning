# oversub-release

由 GPU4 自動執行（issue #192），狀態：失敗（job 狀態見 job.txt，結果檢查見 check.txt）。

## 做了什麼

照 #173 的設定跑 naive 與 heat_t50 各 3 輪：每卡預算 22 GiB、喚醒前看實際記憶體（留 2 GiB）、閒置 30 秒還快取。
跑了 1 小時 30 分後 GPU4 要讓給別人用，手動取消；naive 第 1 輪、heat_t50 第 1、2 輪完整跑完，naive 第 2 輪只跑完 1 倍速。

## 結果

完整的 3 輪約 1,620 次喚醒全部成功，喚醒前檢查沒有一次延後；naive 第 1 輪達標率 82.3/80.1/79.4/74.3%（1、2、4、8 倍速）。
results.csv 是取消後在筆電上用同一支 summarize.py 補算的；check.py 因為輪次不齊判失敗。

## 代表什麼

失敗是人為取消，不是實驗出錯；缺的輪次由 #200、#204 補齊，合併分析寫在 #204 的結果（results/20261127-0951-oversub-release-fill-204/summary.md）。
