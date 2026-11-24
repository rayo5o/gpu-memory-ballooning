"""從 results/ 讀出畫圖要用的數字。只用標準函式庫，CI 不裝 matplotlib 也能測。

每種實驗一個 load_<實驗名稱> 函式，回傳畫圖需要的資料；畫法在 make_all.py。
讀 mem.csv、phases.txt、server log 的方法跟記憶體看板共用 dashboard/make_replay.py。
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import make_replay  # noqa: E402

# 結果資料夾名稱：<日期>-<時間>-<實驗名稱>-<issue 編號>，例如 20261030-0017-smoke-test-24
RESULT_NAME = re.compile(r"^\d{8}-\d{4}-(.+)-\d+$")

# 跟現有 summary.md 一致：1 GB = 1000 MiB
MIB_PER_GB = 1000


def experiment_name(result_dir: Path) -> str | None:
    m = RESULT_NAME.match(result_dir.name)
    return m.group(1) if m else None


def load_smoke_test(result_dir: Path) -> dict:
    """記憶體曲線（每個模型一條）、階段區間、各階段的平均 TTFT。"""
    mem = make_replay.read_mem(result_dir / "mem.csv")
    if not mem:
        raise ValueError(f"{result_dir / 'mem.csv'} 沒有可用的資料")
    names = make_replay.model_names(result_dir)
    t0 = min(r[0] for r in mem)

    series: dict[str, dict] = {}
    for t, pid, mib, _ in sorted(mem):
        info = names.get(pid, {"key": f"PID {pid}", "name": ""})
        s = series.setdefault(info["key"], {"key": info["key"], "name": info["name"], "t": [], "gb": []})
        s["t"].append(t - t0)
        s["gb"].append(mib / MIB_PER_GB)

    marks = make_replay.read_phases(result_dir / "phases.txt")
    phases = [
        {"name": n, "label": make_replay.phase_label(n), "start": t - t0, "end": marks[i + 1][0] - t0}
        for i, (t, n) in enumerate(marks[:-1])
    ]

    # burstA.json 是只壓 A，bothA.json 是 A、B 一起壓時 A 的數字，B 同理
    ttft = {}
    for model in ("A", "B"):
        for phase, prefix in (("alone", "burst"), ("both", "both")):
            path = result_dir / f"{prefix}{model}.json"
            if path.exists():
                ttft[(model, phase)] = json.loads(path.read_text(encoding="utf-8"))["mean_ttft_ms"]

    return {"series": sorted(series.values(), key=lambda s: s["key"]), "phases": phases, "ttft": ttft}


def read_snapshot(path: Path) -> dict[int, float]:
    """mem.csv 只有「PID, MiB」兩欄的版本（某一刻的快照），回傳 {PID: MiB}。"""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            pid, mib = int(parts[-2]), float(parts[-1])
        except (IndexError, ValueError):
            continue  # 空行或 [N/A]
        found[pid] = max(mib, found.get(pid, 0.0))
    return found


def load_launch_check(result_dir: Path) -> list[dict]:
    """每輪一筆：模式、輪次、全部就緒秒數、剛開好時 8 個模型合計記憶體。"""
    rows = []
    with open(result_dir / "results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mem_path = result_dir / f"{r['mode']}-{r['round']}" / "mem.csv"
            total = sum(read_snapshot(mem_path).values()) if mem_path.exists() else None
            rows.append({
                "mode": r["mode"],
                "round": int(r["round"]),
                "startup_s": float(r["startup_s"]),
                "mem_gb": total / MIB_PER_GB if total is not None else None,
            })
    return rows


def load_amd_wake_latency(result_dir: Path) -> list[dict]:
    """R9700 的 wake.csv 跟 wake-latency 同一種格式。跟 5090 並排的圖在 make_all.py。"""
    return load_wake_latency(result_dir)


def load_wake_latency(result_dir: Path) -> list[dict]:
    """每種模型大小一筆：喚醒、從零啟動各次的秒數（不含 run=0 暖機），以及休眠中整張卡的記憶體。"""
    sizes: dict[str, dict] = {}
    with open(result_dir / "wake.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = sizes.setdefault(r["model"], {"model": r["model"], "wake_s": [], "cold_s": [], "mem_sleep_gb": None})
            if r["run"] == "0" or not r["total_s"]:
                continue
            s[f"{r['method']}_s"].append(float(r["total_s"]))
            if r["method"] == "wake" and r["mem_sleep_mib"]:
                s["mem_sleep_gb"] = float(r["mem_sleep_mib"]) / MIB_PER_GB
    # 照參數量排：0.5B、1.5B、3B、7B
    return sorted(sizes.values(), key=lambda s: float(s["model"].rstrip("B")))


def load_switch_cost(result_dir: Path) -> list[dict]:
    """switch-cost 的 switch.csv，每種模型大小一筆：{"model", "time": {做法: 各次秒數}, "rss_gb": {做法: 備份睡著時的主記憶體},
    "idle_gb": {做法: 搬卡前那張卡的記憶體}}。run=0 是探索做法失敗時的紀錄，不算。"""
    sizes: dict[str, dict] = {}
    with open(result_dir / "switch.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["run"] == "0" or not r["total_s"]:
                continue
            s = sizes.setdefault(r["model"], {"model": r["model"], "time": {}, "rss_gb": {}, "idle_gb": {}})
            s["time"].setdefault(r["method"], []).append(float(r["total_s"]))
            for key, col in (("rss_gb", "host_rss_mib"), ("idle_gb", "mem_idle_mib")):
                if r[col]:
                    s[key].setdefault(r["method"], []).append(float(r[col]) / MIB_PER_GB)
    for s in sizes.values():
        for key in ("rss_gb", "idle_gb"):
            s[key] = {m: sum(v) / len(v) for m, v in s[key].items()}
    return sorted(sizes.values(), key=lambda s: float(s["model"].rstrip("B")))


def load_replay_results(result_dir: Path, name: str = "results.csv") -> dict[str, dict[int, list[dict]]]:
    """main-baseline、main-router、main-oversub 的 results.csv：{做法: {幾倍速: [每輪的 TTFT 達標比例與 p95]}}。
    name 給補跑合併後的檔名，例如 oversub-migrate-fill 的 combined.csv。"""
    modes: dict[str, dict[int, list[dict]]] = {}
    with open(result_dir / name, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            modes.setdefault(r["mode"], {}).setdefault(int(r["speedup"]), []).append({
                "attainment": float(r["ttft_slo_attainment"]),
                "ttft_p95_s": float(r["ttft_p95_s"]) if r["ttft_p95_s"] else None,
            })
    return modes


def load_per_model(result_dir: Path) -> dict[str, dict[int, dict[str, float]]]:
    """每個模型的 2 秒達標比例，3 輪平均：{做法: {幾倍速: {模型: 比例}}}。讀 <做法>-<輪>/scale-*/summary.json。"""
    runs: dict[str, dict[int, dict[str, list[float]]]] = {}
    for path in sorted(result_dir.glob("*-*/scale-*/summary.json")):
        mode = path.parent.parent.name.rsplit("-", 1)[0]
        speed = round(1 / float(path.parent.name.removeprefix("scale-")))
        per_model = json.loads(path.read_text(encoding="utf-8"))["per_model"]
        by_model = runs.setdefault(mode, {}).setdefault(speed, {})
        for model, s in per_model.items():
            by_model.setdefault(model, []).append(s["ttft_slo_attainment"])
    return {mode: {speed: {m: sum(v) / len(v) for m, v in models.items()} for speed, models in speeds.items()}
            for mode, speeds in runs.items()}


def request_counts(trace: Path) -> dict[str, int]:
    """流量檔裡每個模型有幾個請求。"""
    counts: dict[str, int] = {}
    with open(trace, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                model = json.loads(line)["model"]
                counts[model] = counts.get(model, 0) + 1
    return counts


def request_arrivals(trace: Path) -> dict[str, float]:
    """流量檔裡每個請求的到達秒數：{request_id: arrival_s}。這是原始時間，沒有乘上播放速度。"""
    arrivals: dict[str, float] = {}
    with open(trace, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                arrivals[row["request_id"]] = float(row["arrival_s"])
    return arrivals


def run_dirs(result_dir: Path) -> dict[tuple[str, int], Path]:
    """每一輪的資料夾：{(做法, 輪): 路徑}。

    有 combined.csv 的結果是補跑後合併的（例如 oversub-migrate-fill），每輪照 source 欄
    到對應的結果資料夾找，例如第 1、2 輪在 oversub-migrate-140；沒有 combined.csv 就是本資料夾的 <做法>-<輪>。
    """
    combined = result_dir / "combined.csv"
    if combined.exists():
        with open(combined, encoding="utf-8") as f:
            return {(r["mode"], int(r["round"])): result_dir.parent / r["source"] / f"{r['mode']}-{r['round']}"
                    for r in csv.DictReader(f)}
    found = {}
    for path in sorted(result_dir.glob("*-*/scale-*")):
        mode, rnd = path.parent.name.rsplit("-", 1)
        if rnd.isdigit():
            found[(mode, int(rnd))] = path.parent
    return found


def load_ttft(result_dir: Path, modes: set[str] | None = None) -> dict[str, dict[int, list[dict[str, float | None]]]]:
    """逐筆的 TTFT：{做法: {幾倍速: [每輪一個 {request_id: 秒數}]}}，各輪照輪次排。讀 <做法>-<輪>/scale-*/requests.jsonl。

    秒數從預定到達時間算起（ttft_from_arrival_s，2 秒達標比例用的就是它）；沒有成功回應的請求是 None，
    算達標比例時一樣算在分母。任何門檻的達標比例都能從這裡算。modes 給了就只讀這些做法。
    """
    out: dict[str, dict[int, list[dict[str, float | None]]]] = {}
    for (mode, _), run in sorted(run_dirs(result_dir).items()):
        if modes is not None and mode not in modes:
            continue
        for path in sorted(run.glob("scale-*/requests.jsonl")):
            speed = round(1 / float(path.parent.name.removeprefix("scale-")))
            ttft: dict[str, float | None] = {}
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    ttft[r["request_id"]] = r.get("ttft_from_arrival_s") if r.get("status") == "ok" else None
            out.setdefault(mode, {}).setdefault(speed, []).append(ttft)
    return out


def attainment(ttft: dict[str, float | None], slo_s: float) -> float:
    """一輪的達標比例：TTFT 在 slo_s 秒內的請求 ÷ 全部請求（沒有回應的也算在分母）。"""
    return sum(1 for t in ttft.values() if t is not None and t <= slo_s) / len(ttft)


def percentile(sorted_values: list[float], q: float) -> float:
    """線性內插的百分位，q 介於 0 到 1。跟 replay/client.py 算 p50、p95 的方法相同。"""
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def ttft_summary(runs: list[dict[str, float | None]], slos: tuple[float, ...]) -> dict:
    """一種做法、一個倍速的各輪（load_ttft 的一格），每個數字先每輪各算一次再平均：

    - attainment：{門檻秒數: 達標比例}，分母是全部請求（含失敗與被拒絕）
    - responded：有回應（status 為 ok）的比例
    - median_s、p95_s：有回應的請求 TTFT 的中位數與第 95 百分位（秒）
    """
    def mean(values):
        return sum(values) / len(values)

    ok = [sorted(t for t in r.values() if t is not None) for r in runs]
    return {
        "rounds": len(runs),
        "requests": mean([len(r) for r in runs]),
        "attainment": {s: mean([attainment(r, s) for r in runs]) for s in slos},
        "responded": mean([len(o) / len(r) for o, r in zip(ok, runs)]),
        "median_s": mean([percentile(o, 0.5) for o in ok]),
        "p95_s": mean([percentile(o, 0.95) for o in ok]),
    }


def gap_vs_fixed(modes: dict[str, dict[int, list[dict]]]) -> dict[str, dict[int, dict]]:
    """每種做法相對固定切分的 2 秒達標比例差距，單位是百分點。

    回傳 {做法: {倍速: {"mean", "low", "high"}}}。low、high 是各輪差距的最小、最大。
    基準是該倍速固定切分各輪的平均。固定切分自己不列入。兩邊請求數不同時，
    比的是這個差距的方向，不是百分比本身。
    """
    out: dict[str, dict[int, dict]] = {}
    for mode, speeds in modes.items():
        if mode == "fixed":
            continue
        out[mode] = {}
        for speed, rows in speeds.items():
            base_rows = modes["fixed"][speed]
            base = sum(r["attainment"] for r in base_rows) / len(base_rows)
            gaps = [(r["attainment"] - base) * 100 for r in rows]
            out[mode][speed] = {"mean": sum(gaps) / len(gaps), "low": min(gaps), "high": max(gaps)}
    return out
