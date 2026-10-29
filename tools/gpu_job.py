#!/usr/bin/env python3
"""從「跑實驗」issue 的內文取出腳本路徑並檢查。給 .github/workflows/gpu.yml 用。

輸入（環境變數）：BODY（issue 內文）、INPUT_SCRIPT（手動觸發時的路徑）、ISSUE（issue 編號）
輸出（stdout，給 GITHUB_OUTPUT）：script、name、result_dir
"""
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELD = "實驗腳本"
PATTERN = re.compile(r"^experiments/([A-Za-z0-9_-]+)/run\.sbatch$")


def from_issue(body: str) -> str:
    # issue 表單送出後，每個欄位會變成「### 欄位名稱」加一段內容
    m = re.search(rf"^###\s*{FIELD}\s*\n+(.+?)\s*$", body, re.M)
    if not m:
        sys.exit(f"錯誤：issue 內文找不到「{FIELD}」欄位，請用「跑實驗」表單開 issue")
    return m.group(1).strip().strip("`")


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

    name = m.group(1)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M")
    issue = os.environ.get("ISSUE") or "manual"
    print(f"script={script}")
    print(f"name={name}")
    print(f"result_dir=results/{stamp}-{name}-{issue}")


if __name__ == "__main__":
    main()
