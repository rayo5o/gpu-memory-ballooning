#!/usr/bin/env python3
"""從「跑實驗」issue 的內文取出腳本路徑並檢查。給 .github/workflows/gpu.yml 用。

輸入（環境變數）：BODY（issue 內文）、INPUT_SCRIPT（手動觸發時的路徑）、ISSUE（issue 編號）
輸出（stdout，給 GITHUB_OUTPUT）：script、name、result_dir
issue 觸發時另外檢查對照組與次數（AGENTS.md 4.1），手動觸發不檢查
"""
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERN = re.compile(r"^experiments/([A-Za-z0-9_-]+)/run\.sbatch$")
MIN_REPEATS = 3


def field(body: str, label: str) -> str:
    # issue 表單送出後，每個欄位會變成「### 欄位名稱」加一段內容；沒填的欄位內容是 _No response_
    m = re.search(rf"^###\s*{label}\s*\n+(.+?)\s*$", body, re.M)
    value = m.group(1).strip().strip("`") if m else ""
    if not value or value == "_No response_" or value.startswith("###"):
        sys.exit(f"錯誤：issue 內文找不到「{label}」欄位或沒填，請用「跑實驗」表單開 issue")
    return value


def repeat_count(text: str) -> int | None:
    """優先取「N 次」的 N，沒寫「次」才取開頭的數字。只取第一個數字會抓到「0.5B」這類模型大小的 0。"""
    m = re.search(r"(?<![\d.])(\d+)\s*次", text) or re.match(r"\s*(\d+)(?![\d.])", text)
    return int(m.group(1)) if m else None


def from_issue(body: str) -> str:
    field(body, "對照組")
    text = field(body, "每種設定跑幾次")
    repeats = repeat_count(text)
    if repeats is None or repeats < MIN_REPEATS:
        got = "認不出次數" if repeats is None else f"認成 {repeats} 次"
        sys.exit(f"錯誤：每種設定至少要跑 {MIN_REPEATS} 次，結果才能比較。「每種設定跑幾次」填的是「{text}」，{got}"
                 "（請寫成「5 次」或以數字開頭）。改好 issue 內文後重新貼上 needs-gpu-run 標籤")
    return field(body, "實驗腳本")


def main() -> None:
    sys.stderr.reconfigure(encoding="utf-8")
    script = os.environ.get("INPUT_SCRIPT") or from_issue(os.environ.get("BODY", ""))
    script = script.removeprefix("sbatch ").strip()
    m = PATTERN.match(script)
    if not m:
        sys.exit(f"錯誤：「{script}」不是 experiments/<名稱>/run.sbatch 的格式")
    if m.group(1) == "_template":
        sys.exit("錯誤：範本不能直接跑，請先複製成自己的實驗資料夾")
    if not (ROOT / script).is_file():
        sys.exit(f"錯誤：main 上沒有 {script}，請先把腳本合併進 main")
    if not (ROOT / script).with_name("check.py").is_file():
        sys.exit(f"錯誤：{m.group(1)} 沒有 check.py。把「怎麼判斷跑成功」寫成 check.py（見 experiments/_template/check.py），"
                 "合併進 main 後重新貼上 needs-gpu-run 標籤")

    name = m.group(1)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M")
    issue = os.environ.get("ISSUE") or "manual"
    print(f"script={script}")
    print(f"name={name}")
    print(f"result_dir=results/{stamp}-{name}-{issue}")


if __name__ == "__main__":
    main()
