#!/usr/bin/env python3
"""把作者的 real_trace.pkl 縮成我們 2 張卡、4 張卡規模的流量檔（JSONL，格式見 replay/README.md）。

原始流量：600 秒、1500 個請求，分給 27 個模型（同一個 llama-7b 加不同 LoRA）。我們每張卡開一大一小兩個模型，
所以 G 張卡只有 2G 個模型。做法是取請求數最多的前 2G 個模型，請求時間原封不動保留，
這樣每個模型「什麼時候忙、什麼時候閒」都跟真實流量一樣；其餘模型的請求捨棄。

對應方式（排名 0 是請求最多的）：前 G 名給 large-0 到 large-(G-1)，接下來 G 名倒著給 small-(G-1) 到 small-0。
倒著排是為了讓每張卡分到的請求量接近：large-0 拿第 1 名，同卡的 small-0 拿第 2G 名。

pickle 檔可以夾帶程式碼，所以只允許還原 trace.Request 這一種類別，其他一律拒絕。

用法：
  python3 traces/scale_trace.py <real_trace.pkl 的路徑>
  python3 traces/scale_trace.py <路徑> --gpus 2 4 --out-dir traces
"""
import argparse
import collections
import hashlib
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Request:
    """作者 trace.Request 的替身，只收欄位，不執行任何程式。"""

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) == ("trace", "Request"):
            return Request
        raise pickle.UnpicklingError(f"real_trace.pkl 裡出現不允許的類別 {module}.{name}，拒絕讀取")


def load_pickle(path: Path) -> list[Request]:
    with open(path, "rb") as f:
        data = SafeUnpickler(f).load()
    # 作者存的是 [模型名稱清單, 請求清單]
    if not (isinstance(data, list) and len(data) == 2 and isinstance(data[1], list)):
        raise ValueError("格式跟預期的 [模型名稱, 請求清單] 不同")
    return data[1]


def model_names(gpus: int) -> list[str]:
    """依排名排好的我們的模型名稱。"""
    return [f"large-{g}" for g in range(gpus)] + [f"small-{g}" for g in reversed(range(gpus))]


def scale(reqs: list[Request], gpus: int) -> tuple[list[dict], dict[str, str]]:
    """回傳 (JSONL 的每一列, {原始模型: 我們的模型})。"""
    counts = collections.Counter(r.adapter_dir for r in reqs)
    # 請求數相同時照名稱排，結果才固定
    ranked = sorted(counts, key=lambda a: (-counts[a], a))
    mapping = dict(zip(ranked, model_names(gpus)))
    rows = [
        {
            "schema_version": 1,
            "request_id": str(r.req_id),
            "model": mapping[r.adapter_dir],
            "arrival_s": round(float(r.req_time), 6),
            "prompt": r.prompt,
            "max_tokens": int(r.output_len),
            "prompt_tokens": int(r.prompt_len),
        }
        for r in sorted(reqs, key=lambda r: (r.req_time, r.req_id))
        if r.adapter_dir in mapping
    ]
    return rows, mapping


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkl", type=Path, help="作者 repo 裡的 real_trace.pkl")
    ap.add_argument("--gpus", type=int, nargs="+", default=[2, 4], help="要做幾張卡的版本（預設 2 4）")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    reqs = load_pickle(args.pkl)
    print(f"讀到 {len(reqs)} 個請求，sha256 {hashlib.sha256(args.pkl.read_bytes()).hexdigest()}")
    for gpus in args.gpus:
        rows, mapping = scale(reqs, gpus)
        out = args.out_dir / f"real-{gpus}gpu.jsonl"
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{out.name}：{len(mapping)} 個模型、{len(rows)} 個請求（保留 {len(rows) / len(reqs):.0%}）")
        for src, dst in mapping.items():
            print(f"  {dst:<8} ← {src}")


if __name__ == "__main__":
    sys.exit(main())
