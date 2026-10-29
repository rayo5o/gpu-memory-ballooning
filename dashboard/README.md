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
