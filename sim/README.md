# sim：模擬器

對應 [#17](https://github.com/rayo5o/gpu-memory-ballooning/issues/17)。不用 GPU，用程式推算「更多張卡時各做法會怎樣」，並試加 router 還沒做的跨卡搬移。
先用 #16 的 4 卡結果校準，再推算到 32 張卡，跟論文的大規模實驗（§7.4、圖 9a：58 個模型、32 張 H100）對照。

```
python3 -m sim calibrate       # 4 卡校準，約 10 秒
python3 -m sim scale           # 推算到 32 張卡，231 次模擬，約 5 分鐘
python3 -m sim oversub         # 超賣校準（#169），192 次模擬，約 1 分鐘
pip install matplotlib
python3 sim/plot.py            # 畫圖
python3 -m pytest -q sim       # 測試
```

結果與說明：[4 卡校準](out/calibrate/summary.md)、[推算到 32 張卡](out/scale/summary.md)、[超賣校準](out/oversub/summary.md)。

## 怎麼模擬

離散事件模擬：程式只處理「有事發生的時間點」（請求到達、GPU 算完一步、模型醒來），中間直接跳過，所以 10 分鐘的流量幾秒就跑完。

每張卡只模擬兩件事：

- **記憶體**：每個請求佔 (prompt + 已輸出) 個 token 的 KV cache，16 個 token 一塊。放不下就排隊；
  正在跑的請求要長大卻沒空間時，搶占最後加入的那個（丟掉它的 KV，之後重算），跟 vLLM 相同
- **運算**：同一張卡上有工作的模型輪流跑一步。一步的時間 = 固定開銷 + 每個 decode 請求 0.05 毫秒 + prefill token 數 / prefill 速度

前四種做法跟 #16 相同，第五種是本模擬器的延伸。差別只在記憶體怎麼分、誰醒著、會不會搬卡：

| 做法 | 記憶體 | 誰醒著 |
|---|---|---|
| `fixed` | 每個模型固定一塊 KV，用不完也不借人 | 放得進的模型一直醒著，放不進的無法服務 |
| `kvcached` | 同一張卡的模型共用剩下的空間 | 同上 |
| `paper` | 共用 | 直接用 `router/policies.py` 的 `PaperPolicy`：Moore–Hodgson 挑請求、Algorithm 1 決定休眠 |
| `author` | 共用 | 直接用 `router/policies.py` 的 `AuthorPolicy`：閒置 50 秒休眠、每個模型最多 10 個請求在等第一個字 |
| `paper-migrate`（延伸） | 共用 | 同 `paper`，再加兩件 router 還沒做的事：照 Algorithm 1 的建議真的搬卡，以及喚醒時空間不夠就讓同卡閒置最久的模型休眠（讓位） |

`paper`、`author` 跟 GPU 上實際跑的 router 是同一份決策程式，模擬器只負責讓時間前進、回報「第一個字出來了」「請求做完了」。

超賣（#169）：`SimConfig(usable_bytes=...)` 給了記憶體預算，就跟超賣實驗的 router 一樣把 `MemoryBudget` 交給決策程式，
誰喚醒、誰讓位都由 `router/policies.py` 決定，可用 `naive`、`heat`、`paper`、`author`，`fixed` 只用到拒絕。模擬器照 `router/server.py` 執行：
同卡的休眠、喚醒一次一個；`reject_after_s` 秒還沒回第一個字就放棄；`ModelCfg(backup_gpu=...)` 有備份的模型 `paper` 才會搬，原卡權重等休眠做完才釋放。
`python3 -m sim oversub` 讀真機的設定檔，跟 #110、#152、#146、#164 逐格對照。

`paper-migrate` 只搬手上沒有正在跑的請求的模型：醒著但閒置的先在原卡休眠；休眠中的權重本來就在主記憶體，直接改記到新卡，排隊的請求跟著搬，到新卡再喚醒。搬卡的代價就是那次喚醒的時間。搬移門檻用 `SimConfig(migration_threshold=...)` 設，跟 router 的 `--migration-threshold` 相同；`python3 -m sim scale` 對 `paper-migrate` 試 0、0.003、0.1（後兩個跟真機 #146 相同），其他做法都是 0。

## 參數從哪來

| 參數 | 值 | 來源 |
|---|---|---|
| 權重大小、每 token 的 KV 大小、prefill 速度 | 見 `router/__main__.py` 的 `MODEL_TABLE` | 跟 router 共用同一份 |
| 每步固定開銷 | 0.5B 3.2 毫秒、1.5B 4.3 毫秒，依權重線性外推到 3B、7B | #16 2 倍速的 TPOT 中位數 |
| 每個醒著模型的額外開銷 | 1 GiB | #16 vLLM 啟動紀錄：16% 額度扣掉權重與 KV 後剩約 1 GiB |
| GPU 以外的時間（HTTP、tokenize） | 10 毫秒，加在 TTFT 上 | #16 低負載 TTFT 中位數 0.021 秒減去模擬值 |
| 喚醒時間 | 0.5B 0.16 秒、1.5B 0.23 秒、3B 0.35 秒、7B 0.66 秒 | #60 wake-latency |
| 休眠時間（只有超賣時算） | 3B 0.26 秒、7B 0.59 秒，依權重外推到 0.5B、1.5B | #110 router `events.jsonl` 的中位數 |

## 用之前要知道

- `out/scale/` 是 #168 用現在的 `MODEL_TABLE` 重跑的（3B、7B 用 #102 實測的 prefill 速度 34,800、16,000）。0.5B、1.5B 仍是估計值，4 卡校準只用這兩種，重跑後達標比例不變
- 推算（`out/scale/`）裡搬卡多 2 到 6 個百分點，真機 #146 沒有重現。超賣校準照真機的備份與記憶體預算模擬，搬卡跟不搬也差不到 1 個百分點，
  所以差在推算可以把任何模型搬到任何一張卡，見 `out/oversub/summary.md`
- 超賣時各做法的絕對達標比例大多跟真機差 3 個百分點以內，但「照熱度讓位比單純隨用隨借好多少」對運算速度很敏感，模擬不準，見 `out/oversub/summary.md`
- 高負載時模擬的 TTFT 中位數比真實低約 30%（16 倍速 0.030 對 0.043 秒）：同卡模型搶 GPU 的程度被低估。達標比例不受影響，因為差距遠小於 2 秒目標
- `paper`、`author` 沒有搬卡：Algorithm 1 建議搬卡時模型留在原卡，跟 router 相同。所以每張卡各自獨立，卡變多不會讓熱門模型分散到別張卡
- `paper-migrate` 不搬正在處理請求的模型，也沒有模擬搬移時 PCIe 或網路的頻寬競爭；真實系統搬一個忙碌的模型更複雜
- 喚醒要等權重放得回卡上；放不下就等別的模型休眠或 KV 釋放。流量結束 300 秒後還沒做完的請求算未達標
- 推算用的流量是把 `traces/real-4gpu.jsonl` 的 8 條模型流量各複製多份、時間錯開，不是新的真實流量；模型大小 0.5B 到 7B 混用，見 `workload.py`
- 論文用 H100 80 GB、58 個模型（含 70B，用多卡張量平行），我們用 RTX 5090 32 GB、64 個 0.5B 到 7B 的模型，所以只比趨勢，不比數字
