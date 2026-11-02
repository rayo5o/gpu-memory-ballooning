# router

對應 [#16](https://github.com/rayo5o/gpu-memory-ballooning/issues/16) 第二階段。夾在重播程式（`replay/`）和 vLLM 之間：
請求先到 router，由排程做法決定什麼時候轉送、哪些模型休眠或喚醒，串流回覆原樣轉回。

```
python3 -m router --endpoints <launch.py 的 endpoints.json> --policy paper --out-dir <輸出資料夾>
python3 -m replay --trace <流量檔> --endpoints <輸出資料夾>/endpoints.json --out-dir ...
```

router 開始收請求後才寫出 `<輸出資料夾>/endpoints.json`（每個模型的網址都指向 router），每個決策寫進 `events.jsonl`。
vLLM 要用 `--enable-sleep-mode` 啟動，並設 `VLLM_SERVER_DEV_MODE=1`。實驗腳本見 `experiments/main-router/`。

## 兩種做法

兩者都在請求送到休眠中的模型時立刻喚醒它，等喚醒完成再轉送。

| | `paper`（論文 §6.1–6.2，用 `scheduler/`） | `author`（作者公開程式，見 [差異整理](../docs/論文與程式差異.md)） |
|---|---|---|
| 先送誰 | 每張卡用 Moore–Hodgson 挑能在 TTFT 期限內完成的請求；已逾期的照樣送出，記為 `late` | 依 `arrival + SLO - clamp(prompt × 0.5 / 1024, 0.2, 2.0)` 排序（L01） |
| 擋住誰 | 預估來不及的請求留在佇列，下一輪再排 | 某模型還沒回第一個字的請求超過 10 個就先不送它的，門檻用每輪開始時的快照（L04） |
| 誰休眠 | 每 10 秒用最近 30 秒的 token 流量跑 Algorithm 1，放不下且手上沒請求的模型休眠 | 距上次收到請求超過 50 秒、手上沒請求就休眠，不看記憶體（G04） |

另有 `naive`（[#100](https://github.com/rayo5o/gpu-memory-ballooning/issues/100) 超賣實驗的「單純隨用隨借」）：請求先到先送，不主動讓模型休眠。

## 超賣：喚醒前先看記憶體（#100）

模型權重加起來超過卡的記憶體時，不能一有請求就喚醒，否則會爆記憶體。給 `--usable-gib`（每張卡給醒著的模型用多少）
和 `--overhead-gib`（每個醒著的模型在權重以外固定佔多少）後，三種做法共用同一套喚醒規則：

1. 請求送到休眠中的模型時先記下來，不立刻喚醒
2. 每輪決策最後，照「第一次要喚醒的時間」先後處理：同卡醒著的模型（權重 + 開銷）加上它放得下，就喚醒
3. 放不下就讓同卡手上沒有請求、最久沒收到請求的模型休眠（讓位），`events.jsonl` 記成 `make_room`；讓了還不夠就等下一輪
4. 同一張卡的休眠、喚醒一次只做一個，照送出的順序，所以讓位的模型睡完、記憶體還出來才開始喚醒。
   vLLM 休眠時會比對整張卡的剩餘記憶體，同卡另一個模型同時在喚醒，它會以為自己的記憶體變多而整個掛掉（#107）

`launch.py` 的 `sleep_after_start` 讓模型開好就休眠，router 讀到 `endpoints.json` 的 `asleep` 就當它一開始在睡。
沒給 `--usable-gib` 時行為跟 #16 一樣（請求一到就喚醒），`sim/` 也走這條路。

## 用之前要知道

- prefill 速度（`__main__.py` 的 `MODEL_TABLE`）：3B、7B 是 RTX 5090 實測值（#102），0.5B、1.5B 還是估計值。3B、7B 實測比原本的估計快約 3.5 倍，0.5B、1.5B 可能也估得偏慢，會影響 `paper` 判斷誰來得及
- 權重大小與每個 token 的 KV 大小由 Qwen2.5 的 config 算出；每張卡以 32 GiB、保留 4 GiB 計
- prompt 的 token 數用字數估，只適用 `traces/` 的「Hello」重複流量
- 「回第一個字」以後端回的第一段串流資料為準
- Algorithm 1 建議搬卡時不搬（還沒實作搬權重），模型留在原卡；`events.jsonl` 的 `placement` 會記下建議
- 沒有搶占：送進 vLLM 之後的排隊與批次由 vLLM 自己處理
- 有請求進來就立刻決策，否則每 20 毫秒一次；筆電上用假後端量過，經過 router 的 TTFT 中位數只多約 1 毫秒

## 測試

```
python3 -m pytest -q router
```

包含兩種做法的決策（含 L01、L04 的反例）與一個假後端的端到端測試（串流轉送、先喚醒再轉送、未知模型回 404）。
