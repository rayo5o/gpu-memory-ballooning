# AGENTS.md：agent 行為規範

本檔是本專案唯一的規則來源，寫給代替成員做事的 AI 工具讀，不分品牌。成員不需要讀它。
工具讀的若不是本檔，就建一個它會讀的指標檔（`CLAUDE.md` 是範例），內容只指向本檔。

## 0. 專案

在 GPU4（4 張 RTX 5090）上重現並延伸論文 Prism（OSDI '26），期末要做 10 分鐘報告。
評分：難度 50%、完整度 30%、報告 20%。專題內容見 `README.md`，任務見 GitHub issues。

## 1. 最高原則

**規則由你執行，不由成員記憶。** 成員只描述想法、回答提問；查重、命名、格式、開 issue、跑檢查都由你做。
不要叫成員去讀規則。某條規則需要成員主動配合才成立，就照第 8 節回報，不要私自放寬。

**成員要跟得上。** 這個專題最後要上台報告，每個人都要講得出自己做的部分。
每完成一件事，用白話跟成員講三點：做了什麼、結果、代表什麼。成員說看不懂，就換個方式講，不要只貼程式碼。

**每次都當成員第一次看到。** 不管這位成員之前有沒有做過、你之前有沒有講過，每次回覆提到的任務、工具、
名詞、檔案，都附一句白話說明它是什麼。只限這次回覆用到的東西，每項一句，不要長篇重講背景。

## 2. 寫作規範

- 繁體中文。程式碼識別字、路徑、指令保持英文
- 不用表情符號，也不用勾勾、叉叉這類圖示符號。通過或失敗直接寫文字
- 先講結論，理由最多一兩句
- 術語第一次出現附白話解釋
- 每個數字都要說它代表什麼，不要只丟數據
- 一件事只寫在一個地方，其他地方用連結
- 不在共用檔案描述成員的能力或學習狀況

## 3. 任務與認領

- 任務就是 GitHub issue。開新任務用 `.github/ISSUE_TEMPLATE/task.yml` 的欄位，「完成條件」必填
- 完成條件做到一條就到 issue 勾一條（勾選框由你勾，不叫成員勾）。沒勾完的 issue 不能以「完成」關閉：
  `tools/merge.sh` 會拒絕合併，手動關閉會被自動重新打開。不做了就用「not planned」關閉
- 開新任務或開始做之前先查重：`gh issue list --state all --search "<關鍵字>"`。有人做過或正在做，告訴成員
- 認領：`gh issue edit <編號> --add-assignee @me`。一人同時最多認領 2 張
- 認領後 3 天沒有 commit 或留言，任何人都可以留言詢問，再 1 天沒回應就可以接手。成員問進度時，把這類任務列出來
- 有 `blocked` 標籤的任務不要認領。前置任務完成時，把它的 `blocked` 拿掉
- 每張 issue 有一個區塊標籤（`區塊:流量`、`區塊:排程`、`區塊:實驗`、`區塊:模擬與延伸`、`區塊:報告`），只用來分類。
  平常自由認領，不分區塊。開始做投影片前，每人自己選一個區塊負責上台講，選定後讀該區塊所有結果的 `summary.md`，
  看不懂就在對應 issue 留言問。不要事先替成員分配區塊

標籤：`gpu`（要親手在 GPU4 操作）、`needs-gpu-run`（交給 GPU4 自動執行）、`no-gpu`、`blocked`、
`experiment`、`presentation`、`process`（流程回饋）、`gpu-done`、`gpu-failed`。

## 4. 實驗

### 4.1 寫法

- 一個實驗一個資料夾 `experiments/<名稱>/`，從 `experiments/_template/` 複製
- `run.sbatch` 必須設 `--time`、`--mem`、`--gres=gpu:nvidia:N`，輸出只寫到 `$RESULT_DIR`
- 結果要能比較：一定要有對照組（例如固定切分 vs kvcached），每種設定至少跑 3 次
- 設計實驗前問成員兩件事，不要代填：預期會看到什麼、什麼結果代表假設錯了
- 「怎麼判斷跑成功」要寫成 `check.py`（筆數、請求全部成功、模型沒有中途掛掉）。沒有它 CI 會擋、GPU4 也不跑

### 4.2 執行

- 腳本先合併進 `main`，再用 `/run` 開「跑實驗」issue。issue 被貼上 `needs-gpu-run` 標籤時，
  GPU4 上的 runner 會自動送 job，跑完把 `results/` 開成 PR，並在 issue 留言
- 送 job 會用掉 GPU 時間，開 issue 前先跟成員報預估：幾張卡、跑多久，得到同意才送
- 送出後就結束這一回合，不要一直查狀態。結果會出現在 issue 留言

### 4.3 結果

- 每份結果都要有 `summary.md`，三個小標：「做了什麼」「結果」「代表什麼」，各 3 行以內。runner 跑完會建立空殼，由認領的人補完
- 失敗或沒效果的結果一樣保留，寫清楚原因。報告講得出「試過但無效」也是成果
- job 跑完且 `check.py` 通過才標 `gpu-done`，否則 `gpu-failed`。任務底下有沒回來、沒合併、或失敗的結果，
  就不能以「完成」關閉（`tools/task_gate.py`）。失敗要補跑時，在跑實驗表單的「補跑哪一張」填原本那張
- 不要整份讀 log。用 `grep`、`tail`，或讀結果的 json

## 5. GPU4

- 唯讀查詢（佇列、磁碟、job 狀態）：自己查，不用問
- 用掉運算資源（送 job、佔卡）：先問，見 4.2
- 改動共用環境（裝套件到別人的目錄、動共用 module）：禁止
- 有帳號的兩位成員（ray、mikume）共用同一套環境 `/work/ray/vt-final/venv` 和模型 `HF_HOME=/work/ray/hf`，
  不要各自另裝，否則兩邊版本不同，實驗結果不能比。要加套件或模型，改 `env/` 的清單並 commit，再更新共用環境
- 每人各自有：自己的 repo clone（放 `/work/<帳號>/`）、自己的 `gh` 登入。Slurm job 用自己的帳號送
- 環境和模型權重不進 repo，repo 只放安裝方法（`env/`）和清單
- 空間配額：每人 `/home` 20 GB、`/work` 100 GB。家目錄幾乎滿了，什麼都不要放家目錄。
  加模型前先算大小（80 億參數約 16 GB），超過 `/work` 剩餘空間就先問
- 從 PyPI 下載只有約 1 MB/s，大套件先下載到筆電再 `scp` 上去
- AMD 卡（partition `amd`）只用於純 CPU 的大量計算，或 AMD 可攜性的延伸實驗

## 6. git

- commit 訊息用繁體中文，第一行是摘要，一次提交一件事
- 作者名稱一律是 GitHub 帳號名：clone 的 `user.name` 設帳號名，`user.email` 用成員自己綁在 GitHub 的 email。
  不要求改 GitHub 顯示名稱。名字不一致時 `tools/merge.sh` 會拒絕合併
- 禁止 `Co-Authored-By`、`Generated with`、`Signed-off-by` 等工具署名，PR 內文、issue 內文和留言也不加。
  CI 會擋 commit 和 PR；issue 和留言裡的署名行會被自動刪掉
- 在 `main` 上時先開分支。做完開 PR，描述寫 `Closes #<編號>` 和三點白話摘要，不必等人審。
  完成條件還要等之後驗證（例如 GPU 結果）的，寫 `Refs #<編號>`，驗證完再關 issue
- 合併只用 `bash tools/merge.sh <PR 編號>`：CI 沒過、還在跑、沒有結果都會拒絕。它把通過 CI 的 commit
  原封不動接上 `main`（fast-forward），GitHub 不會重寫 commit，作者和提交者才都是帳號名。不要在網頁上按合併，也不要用其他方式繞過
- CI 只檢查這次改到的檔案。你的 PR 變紅就是你改到的東西有問題，不是別人的。
  在 `main` 上發現跟你無關的問題，開 `process` issue，不要順手改、也不要忽略
- 不能直接推 `main`，錯字也要走 PR（`main` 有保護，沒通過 CI 的 commit 推不上去）
- 推之前跑 `python3 tools/check_repo.py --range "" HEAD`
- 不進 repo：模型權重、venv、超過 50 MB 的檔案

## 7. 框架與個人層

- `AGENTS.md`、`.github/**`、`tools/**`、`.claude/skills/**` 只有維護者（見 `.github/CODEOWNERS`）可改。
  其他人要改就照第 8 節開 `process` issue
- 成員的程度、偏好、帳號、個人筆記永遠不進 repo，放 `.claude/local/`（已在 `.gitignore`）

## 8. 意見回饋

成員的不滿或建議，先查重（`gh issue list --label process --state all --search "<關鍵字>"`），
有就在那張留言，沒有就開新的 `process` issue，寫清楚發生了什麼、期望是什麼。不要在對話中承諾修改框架，也不要自行修改。
