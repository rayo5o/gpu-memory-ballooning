#!/usr/bin/env python3
"""把一份實驗結果做成可回放的記憶體看板（單一 HTML 檔，雙擊就能開）。

讀結果資料夾裡的：
  mem.csv       每 0.5 秒一筆「時間戳記,程式編號(PID),記憶體 MiB」，可選第 4 欄 GPU 編號
  phases.txt    每行「時間戳記 階段名稱」
  server_*.log  vLLM 的 log，用來把 PID 對應到模型名稱

字幕（可選）：dashboard/captions/<結果名稱>.json，格式是 {"階段名稱": "字幕"}，
"start" 代表第一個階段之前。也可以用 --captions 指定別的檔案。

用法：
  python3 dashboard/make_replay.py results/20261030-0017-smoke-test-24
  python3 dashboard/make_replay.py <結果資料夾> -o 輸出.html --gpus 4
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPTIONS_DIR = HERE / "captions"
TEMPLATE = HERE / "template.html"
PLACEHOLDER = "/*__REPLAY_DATA__*/null"
RTX5090_MIB = 32607  # nvidia-smi 回報的 RTX 5090 總記憶體

PHASE_LABELS = {
    "idle": "閒置",
    "burstA": "只壓 A",
    "burstB": "只壓 B",
    "both": "A、B 一起壓",
    "end": "結束",
}


def read_mem(path: Path) -> list[tuple[float, int, float, int]]:
    """回傳 (時間, PID, MiB, GPU 編號)。沒有第 4 欄就當成 GPU 0。"""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[2]:
            continue
        try:
            gpu = int(parts[3]) if len(parts) > 3 and parts[3] else 0
            rows.append((float(parts[0]), int(parts[1]), float(parts[2]), gpu))
        except ValueError:
            continue  # nvidia-smi 偶爾輸出 [N/A] 之類的字樣，略過
    return rows


def read_phases(path: Path) -> list[tuple[float, str]]:
    if not path.exists():
        return []
    phases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            phases.append((float(parts[0]), parts[1].strip()))
    return phases


def phase_label(name: str) -> str:
    return PHASE_LABELS.get(re.sub(r"\d+$", "", name), name)


def model_names(result_dir: Path) -> dict[int, dict]:
    """從 server_<代號>.log 找 EngineCore 的 PID 和模型名稱。"""
    found = {}
    for log in sorted(result_dir.glob("server_*.log")):
        key = log.stem.removeprefix("server_")
        text = log.read_text(encoding="utf-8", errors="replace")
        pid = re.search(r"EngineCore(?:_\d+)? pid=(\d+)", text)
        if not pid:
            continue
        name = re.search(r"models--[^/\s']+--([^/\s']+)", text)
        found[int(pid.group(1))] = {"key": key, "name": name.group(1) if name else key}
    return found


def read_captions(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        sys.exit(f"{path} 格式要是 {{\"階段名稱\": \"字幕\"}}")
    return data


def build(result_dir: Path, gpus: int, capacity_mib: int, captions: dict[str, str] | None = None) -> dict:
    mem = read_mem(result_dir / "mem.csv")
    if not mem:
        sys.exit(f"{result_dir / 'mem.csv'} 沒有可用的資料")
    phases = read_phases(result_dir / "phases.txt")
    names = model_names(result_dir)

    t0 = min(r[0] for r in mem)
    t_end = max([r[0] for r in mem] + [t for t, _ in phases])

    # 依第一次出現的順序排模型，顏色跟著模型走，不跟著排名
    order: list[int] = []
    for _, pid, _, _ in sorted(mem):
        if pid not in order:
            order.append(pid)
    models = []
    for i, pid in enumerate(order):
        info = names.get(pid, {"key": str(i + 1), "name": f"PID {pid}"})
        series = [[round(t - t0, 3), round(mib, 1)] for t, p, mib, _ in sorted(mem) if p == pid]
        gpu = next(g for _, p, _, g in mem if p == pid)
        models.append({"key": info["key"], "name": info["name"], "pid": pid, "gpu": gpu, "series": series})
    models.sort(key=lambda m: m["key"])

    return {
        "run": result_dir.name,
        "gpus": max(gpus, 1 + max(m["gpu"] for m in models)),
        "capacityMib": capacity_mib,
        "duration": round(t_end - t0, 3),
        "phases": [{"t": round(t - t0, 3), "name": n, "label": phase_label(n)} for t, n in phases],
        "models": models,
        "captions": captions or {},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="輸出的 HTML，預設 dashboard/out/<結果名稱>.html")
    ap.add_argument("--gpus", type=int, default=1, help="畫幾張卡（預設 1）")
    ap.add_argument("--capacity-mib", type=int, default=RTX5090_MIB, help="每張卡的總記憶體 MiB")
    ap.add_argument("--captions", type=Path, help="字幕檔，預設 dashboard/captions/<結果名稱>.json（沒有就不顯示字幕）")
    args = ap.parse_args()

    captions = read_captions(args.captions or CAPTIONS_DIR / f"{args.result_dir.resolve().name}.json")
    data = build(args.result_dir, args.gpus, args.capacity_mib, captions)
    out = args.out or HERE / "out" / f"{data['run']}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.read_text(encoding="utf-8")
    out.write_text(html.replace(PLACEHOLDER, json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"已輸出 {out}（{len(data['models'])} 個模型，{data['duration']:.0f} 秒，{len(captions)} 段字幕）")


if __name__ == "__main__":
    main()
