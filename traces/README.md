# traces

流量資料。`chutes/` 是公開流量分析（#10，見 [chutes/README.md](chutes/README.md)）；這一層放實驗要重播的縮小版流量（#11）。

## 檔案

| 檔案 | 規模 | 模型 | 請求數 | 平均每秒請求 |
|---|---|---|---|---|
| `real-2gpu.jsonl` | 2 張卡 | `large-0`、`large-1`、`small-0`、`small-1` | 877 | 1.5 |
| `real-4gpu.jsonl` | 4 張卡 | `large-0` 到 `large-3`、`small-0` 到 `small-3` | 1,112 | 1.9 |
| `real-8gpu.jsonl` | 8 張卡 | `large-0` 到 `large-7`、`small-0` 到 `small-7` | 1,380 | 2.3 |
| `chutes-4gpu.jsonl` | 4 張卡 | `large-0` 到 `large-3`、`small-0` 到 `small-3` | 1,112 | 1.9 |

模型名稱對應 `launch/` 每張卡一大一小的設定。格式是重播程式讀的 JSONL，欄位定義見 [replay/README.md](../replay/README.md#給-11-的-jsonl-格式)。
請求量要加大時不用改檔案，用重播程式的 `--time-scale`（例如 0.5 是兩倍速）。

## 怎麼來的

來源是作者 repo [Multi-LLM/prism-research](https://github.com/Multi-LLM/prism-research) 附的 `real_trace.pkl`
（sha256 `e36022a9eb4bb40f5acb2bcf2c5db00213e42275523dc1440c0c9f49de93f2c8`，不進 repo）：600 秒、1,500 個請求，
分給 27 個模型（同一個 llama-7b 加不同 LoRA），最熱門的 3 個模型就占一半請求，而且誰最熱門會隨時間換。

```
python3 traces/scale_trace.py <real_trace.pkl 的路徑>
```

G 張卡只開得了 2G 個模型，所以取請求數前 2G 名，到達時間原封不動，其餘捨棄（2 卡保留 58%、4 卡保留 74%）。
前 G 名給大模型、接下來 G 名倒著給小模型，讓每張卡的請求量接近。對應表由腳本印出，4 卡版：

| 我們的模型 | 原始模型 | 請求數 |
|---|---|---|
| `large-0` | `dummy-lora-7b-rank-8-2` | 296 |
| `large-1` | `dummy-lora-7b-rank-8-10` | 262 |
| `large-2` | `dummy-lora-7b-rank-8-0` | 199 |
| `large-3` | `dummy-lora-7b-rank-8-5` | 120 |
| `small-3` | `dummy-lora-7b-rank-8-6` | 67 |
| `small-2` | `dummy-lora-7b-rank-8-4` | 66 |
| `small-1` | `dummy-lora-7b-rank-8-7` | 56 |
| `small-0` | `dummy-lora-7b-rank-8-15` | 46 |

「規模」是每卡一大一小時要幾張卡。8 卡版是 #114 拿來在 4 張卡上每卡放 4 個模型（超賣）用的，請求數由多到少是 `large-0` 到 `large-7`、`small-7` 到 `small-0`。

2 卡版取前 4 名：`large-0`、`large-1` 同上，`small-1` 是 rank-8-0，`small-0` 是 rank-8-5。

## Chutes 版（#171）

`chutes-4gpu.jsonl` 是第二份流量，用來確認主實驗的結論換了流量還成立。來源是 Chutes 公開流量第 0 個檔案（[chutes/README.md](chutes/README.md)），
跟 `real-4gpu.jsonl` 一樣是 600 秒、8 個模型、1,112 個請求，格式相同，可以直接換掉。

```
pip install duckdb
python3 traces/chutes/fetch.py --tokens   # 下載第 0 個檔案的模型、API 種類、時間、輸入與輸出 token 數，約 930 MB、6 分鐘
python3 traces/chutes_trace.py            # 約 10 秒，寫出 chutes-4gpu.jsonl，印出下面的數字
```

1. 只留對話、補全類的請求（`chat`、`chat_stream`、`completion`、`completion_stream`），輸入、輸出都至少 1 個 token
2. 從檔案開頭切成 600 秒的窗口（完整的有 2,672 個），每個窗口取請求最多的 8 個模型。
   這 8 個模型的請求數從 304 到 81,870 個，選落在中位數 45,646 個的窗口（第 2,045 個，檔案開頭後第 340.8 小時），代表平常的 10 分鐘
3. 2 張卡消化不了 4 萬多個請求，所以用固定種子（171）隨機抽 1,112 個（2.4%）。每個請求被抽中的機會一樣，各模型的比例和忙閒的時間照原樣縮小
4. 模型照抽樣後的請求數排名，跟作者流量同樣的規則命名（前 4 名 `large-0` 到 `large-3`，接下來倒著給 `small-3` 到 `small-0`）
5. token 數照 Chutes 記錄，輸入最多 1,024 個，輸入加輸出最多 2,000 個。重播走 chat API，Qwen 的對話模板固定多 30 個 token，
   加起來才放得進 `max_model_len` 2048。prompt 一樣是「Hello」重複 `prompt_tokens` 次

| 我們的模型 | Chutes 的模型 | 窗口內請求數 | 抽樣後 |
|---|---|---|---|
| `large-0` | deepseek-ai/DeepSeek-V3-0324 | 31,581 | 778 |
| `large-1` | deepseek-ai/DeepSeek-R1 | 6,313 | 145 |
| `large-2` | 沒有公開名稱（`29219694…`） | 1,781 | 46 |
| `large-3` | 沒有公開名稱（`f2281ef7…`） | 1,673 | 37 |
| `small-3` | deepseek-ai/DeepSeek-V3 | 1,553 | 33 |
| `small-2` | Qwen/Qwen2.5-72B-Instruct | 1,160 | 31 |
| `small-1` | chutesai/Mistral-Small-3.1-24B-Instruct-2503 | 756 | 23 |
| `small-0` | 沒有公開名稱（`f85b3111…`） | 829 | 19 |

跟作者流量（`real-4gpu.jsonl`）最大的兩個差別：

- **集中在一個模型**：`large-0` 佔 70%，作者流量最多的模型只佔 27%。這不是窗口挑壞了：全部窗口裡，前 8 名中第一名的佔比中位數是 76%，
  只有 0.07% 的窗口低於 35%。所以固定切分只放每卡 2 個模型，也有 89% 的請求有模型服務（作者流量是 62%）
- **提示長很多**：輸入平均 715 個 token、一半以上（646 個）截在 1,024 個，合計 79 萬個，是作者流量（14.7 萬）的 5.4 倍；
  輸出平均 397 個，合計 44 萬，是 1.5 倍。同樣的播放速度，GPU 要做的 prefill 多很多

## 用之前要知道

- prompt 是作者產生的「Hello」重複 `prompt_len` 次，不是真實對話；`prompt_tokens` 是作者算的長度，Qwen 的 tokenizer 算出來可能略有差異
- 最長一筆 prompt 加輸出是 1,657 個 token，`max_model_len` 至少要 2048
- 原始資料沒有 SLO（延遲目標），檔案裡沒有 `ttft_slo_s`、`tpot_slo_s`，由 #16 決定後再加
