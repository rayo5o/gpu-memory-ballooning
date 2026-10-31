# 多模型流量重播

對應 [#12](https://github.com/rayo5o/gpu-memory-ballooning/issues/12)。依每筆相對時間戳記呼叫指定模型，記錄逐筆 TTFT（第一段生成文字的等待時間）、TPOT（後續每 token 平均時間）和失敗原因。Python 3.10 以上，依賴 `requirements.txt` 的 aiohttp（非同步 HTTP 客戶端）。

## 筆電驗證

在 repo 根目錄安裝依賴，於第一個終端啟動假伺服器：

```bash
python -m pip install -r requirements.txt
python -m replay.mock_server --port 18080 --endpoints-out .claude/local/replay-demo/endpoints.json
```

於第二個終端重播三筆示範請求：

```bash
python -m replay --trace replay/example.jsonl --endpoints .claude/local/replay-demo/endpoints.json --out-dir .claude/local/replay-demo/run-1
python -m unittest replay.test_replay -v
```

Windows 也可使用 `.venv/Scripts/python.exe`；GPU4 使用既有共用環境。假伺服器只驗證 HTTP、串流和計時，沒有模型或 GPU 計算，不能拿其延遲宣稱有加速。

## 和現有啟動程式串接

`launch/launch.py` 寫出 `endpoints.json` 後，將該檔案交給 `--endpoints`。重播器使用其中的 `name` 作為請求 `model`，不會誤用 Hugging Face 權重路徑；`url` 應為根網址或 `/v1`。可選欄位 `served_model` 供中介 router 改寫名稱。

```bash
python -m replay --trace replay/example.jsonl --endpoints "$RESULT_DIR/endpoints.json" --out-dir "$RESULT_DIR/replay-1"
```

這只是已有模型的客戶端命令，不會自動啟動或申請 GPU。若要測 #15 的 router，可產生同格式 endpoints，將各模型的 `url` 都指向該 router。

## 給 #11 的 JSONL 格式

每行一個 JSON object，schema_version 為 1。以 `example.jsonl` 為小型範例；它是工具測試資料，不是 #11 的正式縮小流量。

| 欄位 | 意義 |
|---|---|
| `request_id` | 非空、整份 trace 唯一的字串 |
| `model` | endpoints 中的模型別名，例如 small-0 |
| `arrival_s` | 從本次 replay 起點計算的非負秒數；保留起始 offset |
| `prompt` | 實際送入的非空文字，不自動拿字數當 token 數 |
| `max_tokens` | 要求最多產生的 token 數，正整數 |
| `prompt_tokens` | 可選，來源 tokenizer 算的 prompt token 數，只作 metadata |
| `ttft_slo_s` | 可選，從預定到達時間起算的 TTFT 目標秒數 |
| `tpot_slo_s` | 可選，TPOT 目標秒數 |

可接受作者欄位別名 `req_id`、`arrival_time`、`prompt_len`、`output_len`、`slo_ttft`、`slo_tpot`，依序對應上述欄位。不同名稱同時存在而數值衝突會拒絕。所有時間必須先轉成**秒**；不猜測原始 TPOT 是毫秒，負數 sentinel 也須由 #11 轉為 null 或移除。未知欄位會報錯，避免單位或欄位拼錯被忽略。

只讀 JSONL，不執行 `real_trace.pkl` 裡的物件。pickle 解析、匿名化、模型映射與縮小 trace 屬 #11。不需要等 #11 才能測重播器。

## 負載與時間定義

採開迴路：到時間就發送，不等待前一個請求結束。`--time-scale 0.5` 將所有到達秒數乘上 0.5，代表兩倍速；不改 prompt、輸出上限或 SLO。

`--max-inflight` 限制同時在途請求數，預設 128。滿載時記為 `client_overload`，**不延後送出、不重試、不靜默遺失**。正式量測若有這種狀態，必須先確認客戶端容量是否足夠，不能當成單純服務端退化。

`--timeout-s` 是每筆 HTTP 請求的總時間上限，含連線和串流。HTTP 失敗、timeout、格式錯誤、中斷串流分開記錄。需要 API key 時用 `--api-key-env ENV_NAME`，只在記憶體讀取，不寫入命令紀錄或輸出。

每筆都使用單調時鐘計算 duration：

- `scheduled_s`：縮放後預定到達時間；`sent_s`：實際開始 HTTP 的時間。
- `dispatch_lag_s`：實際送出比預定到達晚多久，用來觀察壓測端是否跟得上。
- `ttft_s`：從 HTTP 開始到第一個非空 content/reasoning 片段；忽略只有 role 的 SSE（逐段傳回的伺服器事件）。
- `ttft_from_arrival_s`：從預定到達時間到第一個生成片段。**SLO 達標用這個值**，因此客戶端延誤不會憑空消失。
- `latency_s`：HTTP 開始到整筆完成；`latency_from_arrival_s` 再加上客戶端延誤。
- `tpot_s`：`(最後生成文字時間 - 第一段時間) / (completion_tokens - 1)`；只有 usage 提供真實 token 數、超過一個 token 且觀察到多個文字片段時才計算。chunk 不等於 token，欠缺資料時為 null，不假造 0。

要求標準 `/v1/chat/completions` 的 SSE 串流和 `[DONE]`；沒有完成標記視為失敗，即使已收到部分文字。不是串流的回覆無法量 TTFT，也會回報錯誤。現階段量到的是客戶端生成片段的時間，網路與 chunk 合併會影響精度，不是引擎內部 kernel 計時。

## 輸出與判讀

輸出目錄需是新的結果位置，避免覆寫。三個檔案：

- `requests.jsonl`：逐筆記錄，完成一筆就 flush；不保存 prompt 或生成文字。含成功、失敗與未送出的 overload。中斷執行時只保留已完成部分，不是完整實驗。
- `summary.json`：整體與各模型的數量、狀態、成功 requests/s、p50/p95/p99（第 50、95、99 百分位延遲）。延遲分布只使用成功且可量測值，另附樣本數；百分位採線性內插。
- `manifest.json`：版本、commit、trace/endpoints 的 SHA-256 摘要、參數及是否完整。GPU、driver、模型版本由外層實驗補記。

TTFT 達標率分母為所有有 TTFT 目標的請求，**包含失敗與 overload**。TPOT 缺 token 數或單 token 時無法判定，整體 `tpot_slo_attainment` 為 null，另提供保守下界 `tpot_slo_attainment_lower_bound` 與無法量測的數量；不能把下界當精確達標率。各模型 throughput 使用同一個完整 replay 時窗，包含尾端排空時間。

退出碼 0 表示全部成功；1 表示已完成統計但有失敗；2 是設定或檔案錯誤；130 是使用者中斷。`--ignore-eos` 是 vLLM 擴充，控制是否強制生成到 max_tokens，正式各組設定需相同。

## 狀態與來源

筆電假伺服器與 GPU4 真實模型的功能驗收均已通過，#12 的完成條件已驗證。完整證據見 [GPU4 結果摘要](../results/20261031-1901-replay-smoke-90/summary.md)，可重跑的步驟與獨立檢查條件見 [replay-smoke 說明](../experiments/replay-smoke/README.md)。這份功能驗收不取代正式效能實驗。

- [vLLM 客戶端計時與 SSE 參考](https://github.com/vllm-project/vllm/blob/f81a414faed63b576768487236f98ea5e655fc57/vllm/benchmarks/lib/endpoint_request_func.py)：研究生成片段、usage 與 TTFT 的介面；本專案自行實作。
- [作者 trace 定義](https://github.com/Multi-LLM/prism-research/blob/595ec1f170e75a43897a7a2ad58ac5a9820aa2e8/benchmark/multi-model/trace.py)：用於別名與單位銜接。
- [aiohttp ClientTimeout](https://docs.aiohttp.org/en/stable/client_reference.html#aiohttp.ClientTimeout)：HTTP 總時間上限。
