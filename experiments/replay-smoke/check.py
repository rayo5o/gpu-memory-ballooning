"""獨立驗收 #12：身份、筆數、逐筆延遲、token usage、完整性與服務存活。

python experiments/replay-smoke/check.py RESULT_DIR           # mock 與 GPU 都要通過
python experiments/replay-smoke/check.py RESULT_DIR --mock-only  # 筆電只核對 mock 子目錄
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def validate(root: Path, backends=("mock", "gpu")) -> list[str]:
    errors = []

    def require(condition, message):
        if not condition:
            errors.append(message)
        return bool(condition)

    def read(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("應為 JSON object")
            return data
        except (OSError, ValueError) as exc:
            errors.append(f"{path}: {exc}")
            return {}

    def number(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    trace_bytes = (HERE / "trace.jsonl").read_bytes()
    expected = {row["request_id"]: row for row in map(json.loads, trace_bytes.decode().splitlines())}
    names = {row["model"] for row in expected.values()}
    for backend in backends:
        base = root / backend
        report = read(base / "run.json")
        require(report.get("backend") == backend and report.get("complete") is True and not report.get("error"),
                f"{backend}: 驗收流程沒有完整成功")
        models = report.get("models", [])
        require(isinstance(models, list) and sorted(m.get("name", "") for m in models) == sorted(names),
                f"{backend}: 服務模型清單不符")
        rounds = report.get("rounds", [])
        require(isinstance(rounds, list) and [r.get("round") for r in rounds] == [1, 2, 3],
                f"{backend}: 缺少三輪服務驗證")
        for item in rounds:
            require(item.get("exit_code") == 0 and item.get("servers_alive") is True,
                    f"{backend}: 重播或模型服務失敗")
            require(item.get("model_ids") == {name: [name] for name in names},
                    f"{backend}: endpoint 模型名稱不符")
        if backend == "gpu":
            require(bool(report.get("slurm_job_id")) and bool(report.get("gpu", {}).get("name")),
                    "gpu: 缺少真實 Slurm job 與 GPU 資料")
            expected_sources = {"small-0": "Qwen/Qwen2.5-0.5B-Instruct", "large-0": "Qwen/Qwen2.5-1.5B-Instruct"}
            require({m.get("name"): m.get("source") for m in models} == expected_sources
                    and all(m.get("revision") for m in models), "gpu: 權重來源或 revision 不符")
        endpoint_path = base / "endpoints.json"
        endpoints = read(endpoint_path)
        require(sorted(m.get("name", "") for m in endpoints.get("models", [])) == sorted(names),
                f"{backend}: endpoints 清單不符")
        for index in range(1, 4):
            label = f"{backend}/round-{index}"
            folder = base / f"round-{index}"
            manifest = read(folder / "manifest.json")
            summary = read(folder / "summary.json")
            require(manifest.get("complete") is True and manifest.get("commit"), f"{label}: manifest 不完整")
            require(manifest.get("trace_sha256") == hashlib.sha256(trace_bytes).hexdigest(),
                    f"{label}: 流量檔 hash 不符")
            if endpoint_path.is_file():
                require(manifest.get("endpoints_sha256") == hashlib.sha256(endpoint_path.read_bytes()).hexdigest(),
                        f"{label}: endpoints hash 不符")
            require(manifest.get("time_scale") == 1 and manifest.get("ignore_eos") is True
                    and manifest.get("ttft_slo_clock") == "scheduled_arrival", f"{label}: 重播設定不符")
            try:
                rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
                if any(not isinstance(row, dict) for row in rows):
                    raise ValueError("逐筆紀錄應為 JSON object")
            except (OSError, ValueError) as exc:
                errors.append(f"{label}: 逐筆紀錄讀取失敗：{exc}")
                continue
            require(len(rows) == len(expected) and sorted(str(r.get("request_id")) for r in rows) == sorted(expected),
                    f"{label}: 請求遺失、重複或出現未知 ID")
            overall = summary.get("overall", {})
            require(overall.get("total") == len(expected) and overall.get("successful") == len(expected)
                    and overall.get("status_counts") == {"ok": len(expected)}, f"{label}: summary 成功數不符")
            require(number(summary.get("duration_s")) and summary.get("duration_s", 0) > 0,
                    f"{label}: 缺少有效 replay 時窗")
            for name in names:
                stats = summary.get("per_model", {}).get(name, {})
                count = sum(row["model"] == name for row in expected.values())
                require(stats.get("total") == count and stats.get("successful") == count,
                        f"{label}: {name} 成功數不符")
            for row in rows:
                req = expected.get(str(row.get("request_id")))
                if req is None:
                    continue
                rid = f"{label}/{req['request_id']}"
                require(row.get("model") == req["model"], f"{rid}: 模型路由不符")
                require(row.get("status") == "ok" and row.get("http_status") == 200 and row.get("error") is None,
                        f"{rid}: 請求未成功")
                require(row.get("scheduled_s") == req["arrival_s"], f"{rid}: 預定時間不符")
                keys = ("sent_s", "dispatch_lag_s", "ttft_s", "ttft_from_arrival_s", "latency_s", "latency_from_arrival_s", "tpot_s")
                if require(all(number(row.get(key)) for key in keys), f"{rid}: 延遲缺失或不是非負有限數字"):
                    require(row["sent_s"] >= row["scheduled_s"] - 1e-6, f"{rid}: 早於預定時間送出")
                    require(row["latency_s"] >= row["ttft_s"] > 0, f"{rid}: 首段時間或完成時間不合理")
                    for key in ("ttft", "latency"):
                        require(math.isclose(row[f"{key}_from_arrival_s"], row[f"{key}_s"] + row["dispatch_lag_s"], abs_tol=1e-6),
                                f"{rid}: {key} 到達時間與客戶端延誤對不上")
                    require(row.get("ttft_met") == (row["ttft_from_arrival_s"] <= req["ttft_slo_s"])
                            and row.get("tpot_met") == (row["tpot_s"] <= req["tpot_slo_s"]), f"{rid}: SLO 判斷與延遲不符")
                require(type(row.get("input_tokens")) is int and row["input_tokens"] > 0
                        and type(row.get("output_tokens")) is int and 1 < row["output_tokens"] <= req["max_tokens"]
                        and type(row.get("stream_chunks")) is int and row["stream_chunks"] > 1,
                        f"{rid}: 沒有足夠的串流片段或真實 usage 供 TPOT 計算")
                if backend == "gpu":
                    require(row.get("output_tokens") == req["max_tokens"], f"{rid}: ignore_eos 未產生指定 token 數")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--mock-only", action="store_true")
    args = parser.parse_args()
    errors = validate(args.result_dir, ("mock",) if args.mock_only else ("mock", "gpu"))
    for error in errors:
        print(f"不符：{error}")
    print(f"未通過：{len(errors)} 項不符" if errors else "通過")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
