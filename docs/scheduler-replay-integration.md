# 排程與流量重播第一版交接

這份文件說明 #14（排程決策）與 #12（按時間發請求）的模組邊界，供 #11、#15、#16、#17 接續。執行方法與欄位定義以各模組 README 為準，不在此重複。

## 現有結構與依賴

| 位置 | 責任 | 對應任務 |
|---|---|---|
| `env/` | GPU4 共用套件與模型清單；不是筆電測試依賴 | #5 |
| `launch/` | 開啟 fixed/kvcached 模型、輸出 endpoints.json；任一模型失敗就停止 | #6 |
| `traces/` | 原始流量分析、縮小流量與格式轉換 | #10、#11 |
| `replay/` | JSONL 到達時間轉為串流 HTTP 請求、逐筆 metrics | #12 |
| `scheduler/` | 放置與請求選擇的純決策，不操作 GPU | #14 |
| `experiments/` | Slurm 執行腳本與對照組，輸出到 RESULT_DIR | #7、#8、#16 |
| `results/` | 真實實驗輸出與白話 summary；筆電假資料不可冒充實測 | 各跑實驗任務 |
| `sim/` | 使用相同純排程 API 模擬較大規模，先用四卡結果校準 | #17 |
| `dashboard/` | 從既有 memory log 產生回放看板，與 HTTP replay 不同 | #19 |
| `plots/`、`docs/`、`slides/` | 重畫圖、研究筆記與報告 | #13、#20、#21、#22 |
| `tools/`、`.github/` | GPU runner、PR/CI 檢查；本版沿用、不修改 | 維護者 |

主路徑：#10 分析流量 → #11 輸出 JSONL → #12 發送到 #15 的 router → #16 比較四組。#14 提供 #15 與 #17 的決策函式；#6 提供真實 endpoint。#7 的額外開銷與 #8 的喚醒時間可協助校準 #15 的預估成本，#9 調查回收延遲。#18 的 AMD 可攜性屬獨立延伸。

## 第一版提供什麼

- [scheduler README](../scheduler/README.md)：Algorithm 1 的 KVPR 貪婪放置、搬移門檻、容量檢查；Algorithm 2 的 Moore–Hodgson 與對照策略；單元測試與小規模窮舉。
- [replay README](../replay/README.md)：開迴路重播、與 launch 相容的 endpoint 格式、真實 HTTP/SSE 假伺服器、完整失敗記帳。

## #15 真實系統整合需要做的事

1. 從已量測資料建立 model 快照，統一 bytes、tokens/s、秒；每次傳完整要放置的模型集合。
2. 呼叫 `place_models`。只在權重、runtime、現有 KV 及遷移暫存空間都足夠時套用目標；`migrations` 是建議，不代表已經完成搬移。不要直接改 launch 原始設定就假定模型已遷移。
3. 每張 GPU 建立一個 pending queue，從重播器接收請求。只將已到達且尚未送進引擎的項目傳給 `schedule_requests`。
4. 用 measured prefill speed 建立 Request，統一 clock；本輪 dispatch 後從 pending 移除 accepted，避免重複送出。deferred 的處理與拒絕原因需留下紀錄。
5. 再呼叫 vLLM 休眠／喚醒與引擎 admission。TP 整組完整性、decode 干擾和資源釋放由整合層處理。呼叫端不能把純 Python 排程測試通過當 GPU 已驗證。

## 驗證範圍

筆電可執行：

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q scheduler replay dashboard
python -m scheduler
```

CI（GitHub 自動檢查）會在修改的頂層資料夾執行 `test_*.py`。#12 的假伺服器與真實模型驗收狀態、使用步驟及結果入口，以 [replay README](../replay/README.md#狀態與來源) 為準。這項功能驗收不代表 #16 的正式效能比較已完成，也不自動解除其他任務的相依限制。
