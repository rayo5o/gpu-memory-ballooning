# 記憶體看板

把一份實驗結果做成會動的看板：每張卡一條長條、每個模型一種顏色，下面一張折線圖可以拖曳回放。
輸出是單一 HTML 檔，雙擊用瀏覽器打開就能播放，不用架伺服器。

## 用法

```bash
python3 dashboard/make_replay.py results/20261030-0017-smoke-test-24
# 輸出到 dashboard/out/20261030-0017-smoke-test-24.html（out/ 不進 repo，要用時自己產生）
```

選項：`-o 檔名.html` 指定輸出位置；`--gpus 4` 畫 4 張卡；`--capacity-mib` 改每張卡的記憶體大小（預設 RTX 5090 的 32607 MiB）。

操作：空白鍵播放/暫停，左右鍵前後 5 秒，點折線圖跳到該時間，C 鍵開關字幕。預設 3 倍速，smoke-test 約 1 分鐘播完，適合錄 demo。

## demo 用的兩段

```bash
# 1. 同一張卡兩個模型互借記憶體（#85）：A 忙時借到約 20 GB，閒下來不到半秒還回去，B 再借走
python3 dashboard/make_replay.py results/20261031-1717-release-share-85/release-1 \
  --captions dashboard/captions/release-share-release.json -o dashboard/out/release-share.html

# 2. 超賣時誰醒著（#110 對 #152）：同一張卡、4 倍速，單純隨用隨借與照熱度讓位並排、同步播放
python3 dashboard/make_compare.py --speed 4 --gpu 1 \
  "單純隨用隨借=results/20261102-1247-main-oversub-110/naive-1" \
  "照熱度讓位=results/20261105-1132-main-heat-152/heat_t50-1" \
  --captions dashboard/captions/oversub-4x.json -o dashboard/out/oversub-4x.html
```

第 2 段是 `make_compare.py`：兩邊各畫同一張卡的模型，長條是記憶體（睡著的模型只剩約 1.7 GB），表格即時算每個模型
排隊中的請求數和「2 秒內出現第一個字」的個數。只畫第 1 張卡，因為兩種做法的差別全在這張（47.5% 對 72.0%）；
另一張卡兩邊都是約 69%。字幕依時間切換（`{"秒數": "字幕"}`），預設 2 倍速，約 90 秒播完。
網址後面加 `#t=76` 可以直接從第 76 秒開始，上台時方便跳到換人的那一刻。

## 字幕

錄 demo 用。每個階段一句說明，放在 `dashboard/captions/<結果名稱>.json`，格式是 `{"階段名稱": "字幕"}`，
`start` 代表第一個階段之前。檔案存在就自動載入，也可以用 `--captions` 指定別的檔案。

## 讀哪些檔案

| 檔案 | 內容 |
|---|---|
| `mem.csv` | 每 0.5 秒一筆「時間戳記,PID,MiB」，就是 `nvidia-smi --query-compute-apps=pid,used_memory` 的輸出。可加第 4 欄 GPU 編號 |
| `phases.txt` | 每行「時間戳記 階段名稱」，名稱 `idle`、`burstA`、`burstB`、`both`、`end` 會翻成中文 |
| `server_*.log` | 找 `EngineCore pid=` 把 PID 對到模型；檔名的 `*` 當作模型代號（A、B） |

## 給之後的實驗

多卡實驗要讓看板分卡畫，`mem.csv` 需要第 4 欄 GPU 編號。`nvidia-smi --query-compute-apps` 本身不給卡號，
可以改成查 `gpu_uuid` 再對照 `nvidia-smi --query-gpu=index,uuid`。沒有第 4 欄時全部畫在 GPU 0。
