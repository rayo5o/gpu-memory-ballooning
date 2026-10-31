# 流量重播功能驗收

對應 [#12](https://github.com/rayo5o/gpu-memory-ballooning/issues/12)：確認既有重播工具在假伺服器與真實模型上都能按時間送請求、選對模型、記錄延遲並保存完整結果。這是功能驗收，不比較兩種 backend 的效能，也不宣稱驗證了 Prism 排程或記憶體氣球的加速。

一份合成短流量有六筆請求，分送 `small-0` 與 `large-0` 各三筆，含同時到達與不同時間到達。假伺服器是協定對照；GPU 使用既有 Qwen2.5 的 0.5B 與 1.5B 模型，各配置整卡容量的 30%，關閉 kvcached。每種 backend 重播三輪，各應完成十八筆請求。每輪重設相對時間原點；不把三輪視為三次冷啟動。

## 筆電執行

在 repo 根目錄、已安裝 `requirements.txt` 的環境執行，結果目錄必須是新位置：

```bash
python experiments/replay-smoke/run.py --backend mock --out-dir .claude/local/replay-validation/mock
python experiments/replay-smoke/check.py .claude/local/replay-validation --mock-only
python -m unittest replay.test_replay replay.test_validation -v
```

每個 mock endpoint 只接受自己的模型別名，因此送錯模型會回錯誤。驗收直接呼叫 `python -m replay`，並檢查其實際輸出的逐筆紀錄、summary 與 manifest，不另外寫一個替代重播器。

## GPU4 執行

使用本目錄的 `run.sbatch`，依專案跑實驗流程在 main 合併後送出。一次申請一張 NVIDIA GPU、八個 CPU、48 GiB 主記憶體，Slurm 最長十五分鐘；通常模型啟動占大部分時間，實際生成的輸出合計僅 576 個 token，即十八筆各最多三十二個 token。

程式只讀既有共用權重與環境；離線解析 cached snapshot，記錄模型 revision、vLLM／torch／CUDA 版本及 GPU 名稱。所有模型程序沿用 Slurm 的 `CUDA_VISIBLE_DEVICES`，不把分配到的卡改成實體 GPU 0。只停止本次自己啟動的程序群組。沒有已分配的 Linux Slurm job 時，拒絕 `--backend gpu`。

GPU 跑之前會再執行一遍 mock 對照。兩組完整結果都留在 `$RESULT_DIR`：`mock/` 與 `gpu/`，各含 endpoint 身分、三輪健康檢查、每輪三份重播輸出，以及 CLI／server log。只有一個 backend 成功不算整個 job 通過。

## 通過標準

`check.py` 獨立讀取結果，不只相信退出碼或 summary 的成功標記：

- 每個 backend 三輪，每輪完整保留六個唯一請求，ID、模型與預定秒數都對得上原 trace。
- 每筆 HTTP 成功、沒有 overload、timeout、串流錯誤；兩個 `/v1/models` 身分正確，且每輪後服務仍存活。
- TTFT（首段文字延遲）、TPOT（後續每 token 的平均延遲）皆可量測；usage 有 token 數，多段文字串流。GPU 額外確認 `ignore_eos` 產生指定的三十二個 token。mock 的四個合成 token 只作協定測試。
- 到達時間起算的延遲包含客戶端延誤；SLO（時間目標）判定與數值相符。trace 的目標只用來核對計算，未要求所有請求都達標，也不拿它當效能結論。
- manifest 完整、保留 commit，流量與 endpoints 的 SHA-256 摘要正確，設定未被改掉；GPU 結果另需真實 job、硬體與模型 revision。

`replay/test_validation.py` 會故意刪除請求、改錯路由、把失敗藏在成功 summary 中、移除 TPOT 或竄改 hash，確認結果檢查會拒絕這些情況。結果通過且合併後，才勾選並關閉 #12。
