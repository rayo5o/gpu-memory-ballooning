# demo 影片

期末 demo 影片的錄影程式。影片是 GPU4 上的實機畫面，原速、沒有剪接。

## 影片在演什麼

同一份真實流量（`traces/real-4gpu.jsonl` 中原本送到 GPU 1 的 583 個請求，4 倍速）同時送進兩張 RTX 5090。
每張卡放 2 個 7B 和 2 個 3B 模型，權重加起來約 40 GB，比卡的 32 GB 大，所以一定有模型要睡。

- 左邊：單純隨用隨借（#110 的 `naive`），只讓手上沒事的模型去睡
- 右邊：照熱度讓位（#152，門檻 50%），睡著的模型熱度高出 50% 以上，醒著的就讓位

錄影當次的結果：2 秒內出第一個字的比例，左邊 47.2%，右邊 72.0%；原實驗是 47.5% 對 72.0%。
差距來自流量第 76 秒左右，熱門模型從 large-2 換成 large-1，右邊叫 large-2 讓位，左邊不會。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `demo.sh` | 主控：`job` 開好模型和 router、`show` 錄影那段、`reset` 回到起跑點、`stop` 收工 |
| `live.py` | 左右並排的即時畫面，讀 router 的事件、replay 的結果和 `nvidia-smi`，每 0.25 秒重畫 |
| `make_inputs.py` | 挑出 GPU 1 的請求，產生兩邊的模型設定 |
| `job.sbatch` | 拿 2 張卡，執行 `demo.sh job` |
| `drive.sh` | 在 tmux 裡一個字一個字打指令（srun、nvidia-smi、`demo.sh show`） |
| `record.ps1` | 筆電端：開 Windows Terminal 連進 GPU4，用 ffmpeg 錄視窗 |
| `bashrc` | 錄影時的提示字 |
| `fake_vllm.py` | 筆電測試用的假模型伺服器 |

實驗本身用 repo 原本的 `launch/`、`router/`、`replay/`，參數照抄 `experiments/main-oversub` 和 `experiments/main-heat`。

## 怎麼重錄

在 GPU4 上把本資料夾放到 `/work/ray/vt-demo/demo/`，並寫一個 `site.env`，內容是 `CODE=<repo 的位置>`。

```bash
sbatch demo/job.sbatch                      # 約 4 分鐘後模型開好
# 筆電上（要裝 ffmpeg）：.\demo\record.ps1 -Job <job 編號>
DEMO_JOB=<job 編號> bash demo/demo.sh stop   # 收工
```

再錄一次前要先 `DEMO_JOB=<job 編號> bash demo/demo.sh reset`，因為 router 會記得上一次誰醒著。
沒有 GPU 時可以用 `FAKE=1` 在筆電上測流程，見 `demo.sh` 開頭。
