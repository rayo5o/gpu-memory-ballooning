"""python -m replay --trace TRACE.jsonl --endpoints endpoints.json --out-dir DIR"""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import aiohttp

from .client import parse_endpoints, replay, summarize
from .trace import load_trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--time-scale", type=float, default=1, help="時間戳記乘數；0.5 表示兩倍速，SLO 不變")
    parser.add_argument("--max-inflight", type=int, default=128)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--api-key-env", help="讀取此環境變數的 API key；不寫入結果")
    parser.add_argument("--ignore-eos", action="store_true", help="vLLM 擴充，強制產生到 max_tokens")
    args = parser.parse_args()
    try:
        requests = load_trace(args.trace)
        endpoints = parse_endpoints(json.loads(args.endpoints.read_text(encoding="utf-8-sig")))
        api_key = os.environ[args.api_key_env] if args.api_key_env else None
        args.out_dir.mkdir(parents=True, exist_ok=True)
        # 使用專屬新目錄，避免覆蓋已跑完或跑到一半的紀錄。
        path = args.out_dir / "requests.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            def record(result):
                stream.write(json.dumps(asdict(result), ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            results, duration = asyncio.run(replay(
                requests, endpoints, time_scale=args.time_scale, max_inflight=args.max_inflight,
                timeout_s=args.timeout_s, api_key=api_key, ignore_eos=args.ignore_eos, on_result=record))
        summary = summarize(results, duration)
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1])
        manifest = {"schema_version": 1, "commit": git.stdout.strip() if git.returncode == 0 else None,
                    "python": platform.python_version(), "aiohttp": aiohttp.__version__,
                    "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                    "endpoints_sha256": hashlib.sha256(args.endpoints.read_bytes()).hexdigest(),
                    "time_scale": args.time_scale, "max_inflight": args.max_inflight,
                    "timeout_s": args.timeout_s, "ignore_eos": args.ignore_eos,
                    "ttft_slo_clock": "scheduled_arrival", "complete": len(results) == len(requests)}
        for filename, data in [("summary.json", summary), ("manifest.json", manifest)]:
            (args.out_dir / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                                                + "\n", encoding="utf-8")
        print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
        return 0 if all(r.status == "ok" for r in results) else 1
    except (ValueError, OSError, KeyError) as exc:
        print(f"重播失敗：{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("重播已中斷；requests.jsonl 僅包含已完成請求，不能當完整實驗", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
