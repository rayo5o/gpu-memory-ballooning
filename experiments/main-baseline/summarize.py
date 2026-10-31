#!/usr/bin/env python3
"""把每一輪、每種倍速的重播摘要（scale-*/summary.json）整理成一份 results.csv，一列一次重播。

欄位：mode、round、speedup（幾倍速）、total（流量檔的請求數）、successful（成功回覆）、
overload（重播端忙不過來沒送出的請求，應該是 0）、ttft_slo_attainment（TTFT 在 2 秒內的比例，分母含失敗）、
ttft_p50_s、ttft_p95_s（成功請求從預定到達算起的 TTFT 中位數、第 95 百分位）。
用法：python3 experiments/main-baseline/summarize.py <結果資料夾>
"""
import csv
import json
import re
import sys
from pathlib import Path

FIELDS = ["mode", "round", "speedup", "total", "successful", "overload",
          "ttft_slo_attainment", "ttft_p50_s", "ttft_p95_s"]


def rows(result_dir: Path) -> list[dict]:
    out = []
    for path in sorted(result_dir.glob("*-*/scale-*/summary.json")):
        mode, rnd = re.fullmatch(r"(\w+)-(\d+)", path.parent.parent.name).groups()
        scale = float(path.parent.name.removeprefix("scale-"))
        s = json.loads(path.read_text(encoding="utf-8"))["overall"]
        ttft = s.get("ttft_from_arrival_s") or {}
        out.append({
            "mode": mode, "round": int(rnd), "speedup": round(1 / scale),
            "total": s["total"], "successful": s["successful"],
            "overload": s["status_counts"].get("client_overload", 0),
            "ttft_slo_attainment": s["ttft_slo_attainment"],
            "ttft_p50_s": ttft.get("p50"), "ttft_p95_s": ttft.get("p95"),
        })
    return sorted(out, key=lambda r: (r["mode"], r["round"], r["speedup"]))


def main() -> None:
    result_dir = Path(sys.argv[1])
    found = rows(result_dir)
    with open(result_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(found)
    print(f"寫出 results.csv：{len(found)} 次重播")


if __name__ == "__main__":
    main()
