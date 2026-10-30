# 純 Python 排程核心

對應 [#14](https://github.com/rayo5o/gpu-memory-ballooning/issues/14)。決定模型放哪張卡、當下先處理哪些請求；不啟動模型、不搬移 GPU 記憶體。只使用 Python 標準函式庫，Python 3.10 以上可執行。

```bash
python -m scheduler
python -m unittest scheduler.test_scheduler -v
```

第一個指令會印出兩張卡的模型配置，以及移除一個長請求、保留兩個短請求的範例。數值是示範資料，不是實測結果。

## 模型放置：Prism §6.1、Algorithm 1

```python
from scheduler import GPU, Model, place_models

GiB = 1024 ** 3
plan = place_models(
    [Model(model_id="small-0", weight_bytes=GiB, token_rate=100,
           kv_bytes_per_token=65536, tpot_slo_s=0.05, current_gpu=0)],
    [GPU(gpu_id=0, capacity_bytes=32 * GiB, reserve_bytes=2 * GiB),
     GPU(gpu_id=1, capacity_bytes=32 * GiB, reserve_bytes=2 * GiB)],
    migration_threshold=0,
)
print(plan.assignments, plan.unplaced)
```

- `token_rate`：每秒新 prompt tokens 加上執行中請求產生的 decode tokens，不能直接填 requests/s。
- `kv_bytes_per_token`：單一模型每個 token 跨所有層的 K/V 記憶體量，單位 bytes；不是權重大小。
- `tpot_slo_s`：每個輸出 token 的延遲目標，單位秒。加權成長率是 `token_rate * kv_bytes_per_token / tpot_slo_s`。
- `capacity_bytes - reserve_bytes - sum(weight_bytes)`：該規劃中可共享的 KV 容量。reserve 包含 runtime、CUDA graph、工作 buffer 及安全預算；不應直接使用正在執行引擎的 free memory 再扣一次權重。
- `current_gpu`：目前所在的卡；新模型填 `None`。每輪需傳入所有要放置的模型快照，演算法從空配置重建目標，不會修改輸入。

依加權成長率由高到低放置。`score_mode="paper"` 使用偽碼第 6 行的加入前 KVPR（各卡累積加權成長率除以 KV 容量），同分以 GPU ID 排序。若目前的卡可行，只有 `current_score - best_score > migration_threshold` 才搬移。門檻是 KVPR 的絕對差，不是百分比。

論文正文的「resulting KVPR」也能被理解為加入後的壓力，因此提供 `score_mode="projected"` 作為**明確標記的延伸**：比較 `(既有成長率 + 本模型成長率) / (既有 KV 容量 - 本模型權重)`。預設仍逐步對應 Algorithm 1，不將此延伸偽稱為原演算法。兩者對照測試在 `test_scheduler.py`。

偽碼第 10 行的 `r_k/s_k` 沒有在輸入定義 `r_k`；這裡統一解讀為正文定義的 `token_rate * kv_bytes_per_token / tpot_slo_s`。沒有照抄未定義符號。

第一版額外做容量檢查，保留嚴格大於零的 KV 空間；目前卡放不下時，容量限制優先於搬移門檻。`unplaced` 回報放不下的模型，不能直接當作取消服務的指令。這是貪婪規劃，不保證能找到所有可行的多卡裝箱解。

## 請求排程：Prism §6.2、Algorithm 2

```python
from scheduler import Request, schedule_requests

pending = [Request(request_id="req-1", model_id="small-0", arrival_s=1,
                   prompt_tokens=256, prefill_tokens_per_s=2048, ttft_slo_s=1)]
plan = schedule_requests(pending, now_s=1.1, busy_until_s=1.2)
print([r.request_id for r in plan.accepted])
```

TTFT 是第一段生成文字出現前的延遲；prefill 是處理輸入 prompt 的階段。每個請求的 deadline 為 `arrival_s + ttft_slo_s`，成本為 `prompt_tokens / prefill_tokens_per_s`。速度由獨立 profiling 量得，不能偷用尚未發生的實際執行時間。

Moore–Hodgson 先依 deadline 排序，逐筆加入；如果來不及完成，就從已選集合移除成本最高的請求。max-heap 讓整體複雜度為 O(n log n)。測試用固定種子的 100 組七請求案例，窮舉所有子集合檢查可準時數量，避免只用手寫範例驗證。

回傳 `accepted`（本輪選中的順序）、`deferred`（本輪未選中）、`future`（尚未到達）、`predicted_finish_s`（預估 prefill 完成時間）。三個時間參數都必須使用同一個時鐘；`busy_until_s` 是已占用序列資源可釋放的時間，不是直接把完整 decode 時間當 prefill 成本。

`policy="fcfs"` 是先到先服務、`"edf"` 是 deadline 優先、`"spt"` 是短工作優先，作為對照；這三者保留所有已到達請求，即使預計超時。跨模型分組與對應 GPU 由 #15 負責。

## 接到引擎：休眠與喚醒

`scheduler/runtime.py` 只決定，不啟動 vLLM。`power_plan` 把放置結果分成四種：已在目標卡上的模型要醒、放不下的要睡、同一組分片有人放不下就整組睡、建議搬卡但權重還沒搬的先記下來、不假裝搬完。`GpuQueue.dispatch` 每張卡呼叫一次 `schedule_requests`，本輪選中的請求移出佇列，沒選中的留下並寫進 `events`。`VllmEngine` 對已經開好的伺服器送 `POST /sleep?level=1` 和 `POST /wake_up`。

```bash
python -m unittest scheduler.test_runtime -v
```

4 張卡上跑完一份流量仍是 [#15](https://github.com/rayo5o/gpu-memory-ballooning/issues/15) 的完成條件，要等流量檔，而且送 job 前要先說要用幾張卡、跑多久。

## 邊界與下一步

- 最佳性只適用當下已到達、固定成本、單一序列資源的快照；不保證未知未來、批次並行、實際 GPU 干擾下全域最佳。
- `deferred` 只是決策。#15 必須定義延後、重排或回覆拒絕；不得靜默刪除，否則 #16 的 SLO 分母會失真。
- `shard_group` 可讓同一 TP（多卡平行）模型的**呼叫端明確拆好的分片**分開放置。第一版不自動拆模型，也不保證整組原子放置；任何分片在 `unplaced` 時，#15 不得只啟用半組。不要把獨立分片 API 當成完整的 TP 執行支援。
- 每卡異質容量、reserve、安全檢查、穩定同分順序是工程補充；不宣稱重現論文所有理論界限。休眠、喚醒、遷移暫存空間、decode preemption 與 profiling 仍屬 #15。

## 來源

- [Prism OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/yu-shan)：§6.1–6.2，印刷頁 82–84，Algorithm 1、2。
- Cheriyan、Ravi、Skutella，[A simple proof of the Moore-Hodgson Algorithm for minimizing the number of late jobs](https://www.contrib.andrew.cmu.edu/~ravi/orl21a.pdf)，Operations Research Letters 49 (2021), 842–843，[DOI](https://doi.org/10.1016/j.orl.2021.09.005)。用於確認適用條件和窮舉測試的判準。
- 作者研究原型以 [commit 595ec1f](https://github.com/Multi-LLM/prism-research/tree/595ec1f170e75a43897a7a2ad58ac5a9820aa2e8) 為查閱版本。作者程式與論文的全面差異整理仍由 #13 負責。
