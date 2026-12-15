#!/usr/bin/env python3
"""把超賣實驗的兩種做法做成並排、同步播放的看板（單一 HTML 檔，雙擊就能開）。

每邊畫同一張卡上的模型：長條是當下的記憶體用量，睡著的模型只剩約 1.5 GB，醒著的 7B 有十幾 GB；
旁邊即時算每個模型「到目前為止 2 秒內出現第一個字的請求有幾個」。兩邊重播的是同一份流量，時間軸對齊。

讀每個執行資料夾（例如 results/<結果>/naive-1）裡的：
  mem.csv                      每 0.5 秒一筆；只用「時間戳記,PID,MiB」那幾行（整張卡的 gpu 行略過）
  phases.txt                   各播放速度開始的時間（scale1、scale0.5 ...），用來切出要播的那一段
  server_<代號>.log            把 PID 對到模型代號
  models.yaml                  每個模型在哪張卡
  scale-<乘數>/requests.jsonl  每個請求的到達時間與第一個字的等待時間
  scale-<乘數>/summary.json    這段重播多長

請求時間以該段開始（phases.txt）為準；重播程式啟動要零點幾秒，誤差在 1 秒內。

字幕（可選）：JSON，格式是 {"秒數": "字幕"}，秒數從這段開始算，播到那個時間就換。

用法：
  python3 dashboard/make_compare.py --speed 4 --gpu 1 \\
    "單純隨用隨借=results/20261102-1247-main-oversub-110/naive-1" \\
    "照熱度讓位=results/20261105-1132-main-heat-152/heat_t50-1" \\
    --captions dashboard/captions/oversub-4x.json -o dashboard/out/oversub-4x.html
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_replay import RTX5090_MIB, model_names, read_mem, read_phases  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "compare_template.html"
PLACEHOLDER = "/*__COMPARE_DATA__*/null"
TTFT_SLO_S = 2.0  # 超賣實驗的目標：請求到達後 2 秒內要出現第一個字
_MODEL_LINE = re.compile(r"\{name: ([^,}]+), model: ([^,}]+), gpu: (\d+)")


def scale_name(speed: float) -> str:
    """播放倍速 → 時間乘數的寫法，跟 phases.txt、scale-* 資料夾相同：4 倍速是 0.25。"""
    return f"{1 / speed:g}"


def model_gpus(run_dir: Path) -> dict[str, tuple[int, str]]:
    """models.yaml 裡每個模型的 (卡的順序, 模型名稱)。實驗腳本會把卡號換成 Slurm 分到的卡（例如 2、3），這裡改成 0 起算的順序。"""
    rows = [m.groups() for m in map(_MODEL_LINE.search, (run_dir / "models.yaml").read_text(encoding="utf-8").splitlines())
            if m]
    order = sorted({int(g) for _, _, g in rows})
    return {name.strip(): (order.index(int(g)), hf.strip().split("/")[-1]) for name, hf, g in rows}


def read_requests(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({"model": r["model"], "t": round(r["scheduled_s"], 3),
                         "ttft": None if r.get("ttft_from_arrival_s") is None else round(r["ttft_from_arrival_s"], 3)})
    return rows


def build_run(label: str, run_dir: Path, speed: float, gpu: int) -> dict:
    scale = scale_name(speed)
    phases = dict((name, t) for t, name in read_phases(run_dir / "phases.txt"))
    if f"scale{scale}" not in phases:
        sys.exit(f"{run_dir / 'phases.txt'} 沒有 scale{scale}（{speed:g} 倍速）這一段")
    start = phases[f"scale{scale}"]
    summary = json.loads((run_dir / f"scale-{scale}" / "summary.json").read_text(encoding="utf-8"))
    duration = summary["duration_s"]

    placement = model_gpus(run_dir)
    keys = {pid: info["key"] for pid, info in model_names(run_dir).items()}
    series: dict[str, list] = {}
    for t, pid, mib, _ in sorted(read_mem(run_dir / "mem.csv")):
        key = keys.get(pid)
        if key in placement and placement[key][0] == gpu and start - 1 <= t <= start + duration + 1:
            series.setdefault(key, []).append([round(t - start, 2), round(mib)])
    if not series:
        sys.exit(f"{run_dir} 第 {gpu} 張卡在這段沒有記憶體紀錄")
    requests = [r for r in read_requests(run_dir / f"scale-{scale}" / "requests.jsonl") if r["model"] in series]
    models = [{"key": key, "name": placement[key][1], "series": series[key],
               "requests": [[r["t"], r["ttft"]] for r in requests if r["model"] == key]}
              for key in sorted(series)]
    return {"label": label, "run": f"{run_dir.parent.name}/{run_dir.name}", "models": models}


def read_captions(path: Path | None) -> list[list]:
    """{"秒數": "字幕"} → 依時間排好的 [[秒數, 字幕], ...]。"""
    if path is None:
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return sorted([float(t), str(text)] for t, text in data.items())
    except (AttributeError, ValueError):
        sys.exit(f"{path} 格式要是 {{\"秒數\": \"字幕\"}}")


def build(runs: list[tuple[str, Path]], speed: float, gpu: int, captions: list[list],
          capacity_mib: int = RTX5090_MIB) -> dict:
    sides = [build_run(label, path, speed, gpu) for label, path in runs]
    keys = [[m["key"] for m in s["models"]] for s in sides]
    if any(k != keys[0] for k in keys):
        sys.exit(f"兩邊第 {gpu} 張卡上的模型不一樣：{keys}")
    duration = max(t for s in sides for m in s["models"] for t, _ in m["series"])
    return {"speed": speed, "gpu": gpu, "sloS": TTFT_SLO_S, "capacityMib": capacity_mib,
            "duration": round(max(0.0, duration), 2), "sides": sides, "captions": captions}


def parse_run(text: str) -> tuple[str, Path]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError(f"要寫成「標籤=執行資料夾」：{text}")
    return label, Path(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs=2, type=parse_run, help="「標籤=執行資料夾」，兩個")
    ap.add_argument("--speed", type=float, required=True, help="播哪一段：1、2、4、8 倍速")
    ap.add_argument("--gpu", type=int, default=0, help="畫第幾張卡（0 起算，照 models.yaml 的順序）")
    ap.add_argument("--captions", type=Path, help="字幕檔 {\"秒數\": \"字幕\"}")
    ap.add_argument("-o", "--out", type=Path, required=True, help="輸出的 HTML")
    args = ap.parse_args()

    data = build(args.runs, args.speed, args.gpu, read_captions(args.captions))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.read_text(encoding="utf-8").replace(PLACEHOLDER, json.dumps(data, ensure_ascii=False))
    args.out.write_text(html, encoding="utf-8")
    print(f"已輸出 {args.out}（{args.speed:g} 倍速、第 {args.gpu} 張卡、{data['duration']:.0f} 秒、{len(data['captions'])} 段字幕）")


if __name__ == "__main__":
    main()
