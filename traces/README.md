# traces

流量資料。`chutes/` 是公開流量分析（#10，見 [chutes/README.md](chutes/README.md)）；這一層放實驗要重播的縮小版流量（#11）。

## 檔案

| 檔案 | 規模 | 模型 | 請求數 | 平均每秒請求 |
|---|---|---|---|---|
| `real-2gpu.jsonl` | 2 張卡 | `large-0`、`large-1`、`small-0`、`small-1` | 877 | 1.5 |
| `real-4gpu.jsonl` | 4 張卡 | `large-0` 到 `large-3`、`small-0` 到 `small-3` | 1,112 | 1.9 |
| `real-8gpu.jsonl` | 8 張卡 | `large-0` 到 `large-7`、`small-0` 到 `small-7` | 1,380 | 2.3 |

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

## 用之前要知道

- prompt 是作者產生的「Hello」重複 `prompt_len` 次，不是真實對話；`prompt_tokens` 是作者算的長度，Qwen 的 tokenizer 算出來可能略有差異
- 最長一筆 prompt 加輸出是 1,657 個 token，`max_model_len` 至少要 2048
- 原始資料沒有 SLO（延遲目標），檔案裡沒有 `ttft_slo_s`、`tpot_slo_s`，由 #16 決定後再加
