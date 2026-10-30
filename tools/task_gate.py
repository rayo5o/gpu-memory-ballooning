#!/usr/bin/env python3
"""任務 issue 能不能算完成：它底下的「跑實驗」結果都要回來、合併，而且沒有失敗。

用法：python3 tools/task_gate.py <任務 issue 編號>
通過就以 0 結束；有擋下的原因就印出來並以 1 結束。merge.sh（合併會關閉任務的 PR 前）
和 .github/workflows/checklist.yml（任務以「完成」關閉時）都會執行它。

跑實驗 issue 用內文的「對應的任務 issue」欄位連到任務。下面任一種情況就擋：
- 還沒有結果（GPU4 還在跑，沒有 gpu-done / gpu-failed 標籤）
- 有結果但結果 PR 還沒合併（跑實驗 issue 還開著）
- 失敗（gpu-failed），而且沒有後來成功的跑實驗 issue 在「補跑哪一張」欄位填它
以「不打算做」（not planned）關閉的跑實驗 issue 不算。
"""
import json
import re
import subprocess
import sys


def field(body: str, label: str) -> str:
    m = re.search(rf"^###\s*{label}\s*\n+(.+?)\s*$", body or "", re.M)
    value = m.group(1).strip() if m else ""
    return "" if value == "_No response_" or value.startswith("###") else value


def refs(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"#(\d+)", text)}


def blockers(task: int, issues: list[dict]) -> list[str]:
    runs = [i for i in issues if i["title"].startswith("[跑實驗]") and task in refs(field(i["body"], "對應的任務 issue"))
            and i.get("stateReason") != "NOT_PLANNED"]
    labels = {i["number"]: {lb["name"] for lb in i["labels"]} for i in runs}
    rerun_done = set()
    for i in runs:
        if "gpu-done" in labels[i["number"]] and i["state"] == "CLOSED":
            rerun_done |= refs(field(i["body"], "補跑哪一張"))
    out = []
    for i in sorted(runs, key=lambda x: x["number"]):
        n, lb = i["number"], labels[i["number"]]
        if "gpu-failed" in lb:
            if n not in rerun_done:
                out.append(f"#{n} 的結果沒通過檢查。補跑成功（新的跑實驗 issue 在「補跑哪一張」填 #{n}，結果已合併）才算完成")
        elif "gpu-done" not in lb:
            out.append(f"#{n} 還沒跑完，結果還沒回來")
        elif i["state"] != "CLOSED":
            out.append(f"#{n} 的結果 PR 還沒合併")
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    task = int(sys.argv[1].lstrip("#"))
    data = subprocess.run(["gh", "issue", "list", "--label", "experiment", "--state", "all", "--limit", "1000",
                           "--json", "number,title,body,labels,state,stateReason"],
                          capture_output=True, text=True, encoding="utf-8", check=True).stdout
    found = blockers(task, json.loads(data))
    for b in found:
        print(f"  #{task}：{b}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
