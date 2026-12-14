# 在 RTX 5090 上重現並延伸 Prism

虛擬化技術與應用期末專題。

## 這個專題在做什麼

雲端業者要同時提供幾十個 AI 模型，但大部分模型多數時間沒人用，每個模型各佔一張 GPU 很浪費。
論文 Prism（OSDI '26）借用虛擬機的「記憶體氣球」：從閒置的模型收回 GPU 記憶體，分給忙的模型。

我們要做三件事：

1. 在學校的 GPU4 機器（4 張 RTX 5090 顯示卡）上，重現多個模型共用 GPU 記憶體的效果
2. 照論文自己實作「模型放哪張卡」和「請求先處理誰」的演算法。作者公開的程式碼跟論文描述的不同，我們比較兩者
3. 驗證論文沒實測的宣稱：論文的實驗都在以 NVLink（卡跟卡之間的高速通道）互連的 H100 上做，只宣稱沒有 NVLink 也行。5090 沒有 NVLink，這套方法還有效嗎

## 怎麼開始

1. 接受 repo 的邀請，把 repo clone 到自己電腦
2. 用 Claude Code（或其他 AI 程式工具）打開這個資料夾，輸入 `/pick`
3. AI 會列出你現在能做的任務，照它的引導做。規則由 AI 負責，你不用讀規則檔

常用指令（打在 AI 工具的對話框）：

| 指令 | 做什麼 |
|---|---|
| `/pick` | 挑一個任務並認領 |
| `/run` | 寫好實驗後，交給 GPU4 自動執行 |

其他事直接用講的就好，例如「現在全隊進度如何」「這個流程很難用，幫我回報」。

## 分工方式

所有工作都是 issue（GitHub 上的待辦卡片），全隊共用一個任務池，誰有空誰認領，不事先指派。

只有兩位成員有 GPU4 帳號，但每個人都能跑實驗：實驗腳本寫好、合併後，用 `/run` 開一張 issue，
GPU4 會自動執行，跑完把結果貼回那張 issue。

## AI 使用說明

本專題全程用 Claude Code（AI 程式工具）開發。AI 寫程式和分析，自動檢查負責把關，假設和判讀由成員負責。

**AI 做的事**：寫實驗腳本、`router/`、`scheduler/`、`sim/` 的程式；整理實驗數據、畫圖、寫結果摘要；寫投影片和講稿的初稿。

**怎麼確保 AI 沒有亂做**：

- 規則寫在 [AGENTS.md](AGENTS.md)，AI 每次開工都先讀。例如每個實驗都要有對照組、每組跑 3 次
- 每個實驗都附一支 `check.py`，自動判斷有沒有跑成功：筆數對不對、請求有沒有全部成功、模型有沒有中途掛掉。沒有它，CI 會擋，GPU4 也不會跑
- CI（每次提交時自動跑的檢查）沒過就不能合併。GPU4 跑完由 runner 自動把結果開成 PR，數字不經人手抄寫
- 每份結果都有 `summary.md`，失敗或沒效果的結果也保留。投影片講稿裡的每個數字都標了來源資料夾和 issue 編號

**成員做的事**：設計實驗前先寫下「預期會看到什麼」和「什麼結果代表假設錯了」；結果回來後判讀，決定下一步做哪個實驗；核對 AI 寫的結論和原始數據是否一致。

## 資料夾

| 資料夾 | 放什麼 |
|---|---|
| `experiments/` | 每個實驗一個子資料夾，裡面是在 GPU4 上執行的腳本 |
| `results/` | 實驗結果，每份都有一段白話摘要 `summary.md` |
| `scheduler/` | 我們實作的排程演算法（只做決定，不碰 GPU） |
| `router/` | 夾在請求和模型之間的程式：照排程的決定轉送請求、叫模型休眠或喚醒，超賣實驗都經過它 |
| `replay/`、`traces/` | 流量重播程式、流量資料 |
| `sim/` | 模擬器（推算 32 張卡的規模） |
| `dashboard/` | 即時記憶體看板（demo 用） |
| `env/`、`launch/` | GPU4 的安裝方法與套件清單、啟動多個模型的腳本 |
| `plots/`、`docs/`、`slides/` | 圖、調查筆記、投影片 |
| `tools/` | 自動化用的腳本 |

## 參考資料

排程與流量重播的第一版介面、測試與交接方式，見 [整合說明](docs/scheduler-replay-integration.md)。
其中 [scheduler/](scheduler/README.md) 是不用 GPU 的決策程式，[replay/](replay/README.md) 是按時間送出請求與記錄延遲的工具。

論文第 6 節與作者公開排程程式的逐項比對，見 [論文與程式差異](docs/論文與程式差異.md)，
包含固定版本的檔案行號、可重現的 CPU 核對，以及接到真實服務前要確認的限制。

- S. Yu et al., "Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning," OSDI 2026. https://www.usenix.org/conference/osdi26/presentation/yu-shan
- kvcached（論文開源的記憶體氣球程式）：https://github.com/ovg-project/kvcached
- 作者公開的完整系統：https://github.com/Multi-LLM/prism-research
- C. A. Waldspurger, "Memory Resource Management in VMware ESX Server," OSDI 2002.
