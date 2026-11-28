# plots

從 `results/` 重畫所有圖。在 repo 根目錄執行：

```
pip install matplotlib
python3 plots/make_all.py
```

圖輸出到 `plots/<結果名稱>/*.png`。還沒有畫法的實驗會列出來並略過。

## 加新實驗的圖

1. `data.py` 加 `load_<實驗名稱>`：讀結果、回傳數字，只用標準函式庫
2. `test_data.py` 加測試（CI 不裝 matplotlib，所以只測 `data.py`）
3. `make_all.py` 加 `plot_<實驗名稱>`，登記到 `PLOTTERS`

實驗名稱就是結果資料夾名稱去掉前面的日期時間和後面的 issue 編號，例如 `20261030-0017-smoke-test-24` 是 `smoke-test`。

## 差距的信賴區間（#167）

兩種做法的 2 秒達標比例差距可不可信，跨好幾份結果一起算，不走上面的 `PLOTTERS`：

```
python3 plots/bootstrap.py           # 寫出 plots/bootstrap/differences.csv、methods.csv，印出 Markdown 表
python3 plots/bootstrap.py --plot    # 另外畫 plots/bootstrap/differences.png（需要 matplotlib）
```

方法、結果與限制見 [docs/小差距的信賴區間.md](../docs/小差距的信賴區間.md)。
逐筆紀錄由 `data.load_ttft` 讀：{做法: {幾倍速: [每輪 {request_id: TTFT 秒數}]}}，有 `combined.csv` 的結果會照 `source` 欄到對應的資料夾找各輪。

## TTFT 門檻敏感度（#166）

把 2 秒換成 2、5、10、30、60 秒，重算 7 份超賣結果的達標比例，另外算有回應的比例、TTFT 中位數與第 95 百分位：

```
python3 plots/thresholds.py           # 寫出 plots/thresholds/summary.csv，印出 4、8 倍速的 Markdown 表
python3 plots/thresholds.py --plot    # 另外畫 plots/thresholds/5090x2.png、5090x4.png、r9700x4.png（需要 matplotlib）
```

每格的數字由 `data.ttft_summary` 從 `data.load_ttft` 的各輪算出。結果與解讀見 [docs/門檻敏感度.md](../docs/門檻敏感度.md)。

## 目前有的圖

| 實驗 | 圖 | 說明什麼 |
|---|---|---|
| smoke-test | `memory_timeline.png` | 同一張卡上兩個模型的記憶體隨負載伸縮 |
| smoke-test | `ttft_by_phase.png` | 單獨壓與一起壓時，第一個字出現前的平均等待時間 |
| launch-check | `startup_memory.png` | 剛開好時 8 個模型合計佔用的記憶體，kvcached 對 fixed |
| launch-check | `startup_time.png` | 8 個模型全部就緒的時間，kvcached 對 fixed |
| wake-latency | `wake_vs_cold.png` | 四種大小的模型休眠後喚醒、從零啟動各要幾秒 |
| amd-wake-latency | `wake_vs_5090.png` | R9700 與 5090 的喚醒時間並排，只比方向 |
| main-baseline | `main_attainment.png` | 主實驗：各做法在不同播放速度下的 TTFT 達標比例與最慢 5% 的 TTFT |
| main-router | `main_attainment.png` | 主實驗四種做法合在一張（加上最新一份 main-baseline） |
| main-oversub | `main_attainment.png` | 超賣主實驗：固定切分、單純隨用隨借、兩種排程在 1 到 8 倍速的達標比例與 p95 |
| amd-oversub | `main_attainment.png` | 4 張 R9700 的超賣：四種做法在 1 到 8 倍速的達標比例與 p95 |
| amd-oversub | `oversub_vs_5090.png` | R9700 與 5090 相對固定切分的差距並排，只比方向 |
| main-maxawake | `main_attainment.png` | 讓位加上時間上限（N = 5、20 秒）跟 main-oversub 的四種做法畫在同一張 |
| main-heat | `main_attainment.png` | 照熱度讓位（門檻 20%、50%、100%）跟 main-oversub 的四種做法畫在同一張 |
| main-heat | `per_model.png` | 4、8 倍速每個模型的達標比例，看最忙的模型有沒有醒著 |
| amd-heat | `main_attainment.png` | 4 張 R9700 照熱度讓位跟 amd-oversub 的四種做法畫在同一張 |
| amd-heat | `per_model.png` | 同 main-heat，16 個模型、4 張卡 |
| oversub-heat | `main_attainment.png` | 4 張 5090 每卡 20 GiB 照熱度讓位，跟同預算的單純隨用隨借、#114 的固定切分畫在同一張 |
| oversub-heat | `per_model.png` | 同 main-heat，16 個模型、4 張卡 |
| many-small | `main_attainment.png` | 每卡 8 個 1.5B、同時醒 4 個：固定切分、單純隨用隨借、論文排程、照熱度讓位在 1 到 8 倍速的達標比例與 p95 |
| many-small | `per_model.png` | 同 main-heat，16 個 1.5B、2 張卡，四種做法並排 |
| switch-cost | `switch_time.png` | 模型換到另一張卡的六種做法各要幾秒，和原地喚醒、冷啟動畫在一起 |
| switch-cost | `backup_memory.png` | 新卡上的備份睡著時佔多少主記憶體和卡上記憶體 |
