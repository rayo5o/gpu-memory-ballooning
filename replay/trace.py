"""JSONL trace 介面；不載入 pickle，也不在這裡重新產生或縮放流量資料。"""

import json
import math
from dataclasses import dataclass
from pathlib import Path


def finite(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} 必須是有限數值")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} 必須{'大於' if positive else '不小於'} 0")
    return float(value)


def integer(value, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 必須是至少 {minimum} 的整數")
    return value


def text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必須是非空字串")
    return value


@dataclass(frozen=True)
class TraceRequest:
    request_id: str
    model: str
    arrival_s: float
    prompt: str
    max_tokens: int
    prompt_tokens: int | None = None
    ttft_slo_s: float | None = None
    tpot_slo_s: float | None = None

    def __post_init__(self) -> None:
        text(self.request_id, "request_id")
        text(self.model, "model")
        finite(self.arrival_s, "arrival_s")
        text(self.prompt, "prompt")
        integer(self.max_tokens, "max_tokens", 1)
        if self.prompt_tokens is not None:
            integer(self.prompt_tokens, "prompt_tokens", 0)
        for name in ("ttft_slo_s", "tpot_slo_s"):
            value = getattr(self, name)
            if value is not None:
                finite(value, name, positive=True)


# 與作者 trace.Request 的命名銜接；所有 SLO 單位一律是秒，呼叫端先轉換。
ALIASES = {"req_id": "request_id", "arrival_time": "arrival_s", "prompt_len": "prompt_tokens",
           "output_len": "max_tokens", "slo_ttft": "ttft_slo_s", "slo_tpot": "tpot_slo_s"}


def parse_row(row: dict) -> TraceRequest:
    if not isinstance(row, dict):
        raise ValueError("每列必須是 JSON object")
    row = dict(row)
    version = row.pop("schema_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("只支援 schema_version=1")
    for source, target in ALIASES.items():
        if source in row:
            value = row.pop(source)
            if target in row and row[target] != value:
                raise ValueError(f"{source} 與 {target} 相互矛盾")
            row[target] = value
    try:
        return TraceRequest(**row)
    except TypeError as exc:
        raise ValueError(f"trace 欄位不符：{exc}") from exc


def load_trace(path: Path) -> list[TraceRequest]:
    requests = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                request = parse_row(json.loads(line))
                if request.request_id in seen:
                    raise ValueError(f"request_id 重複：{request.request_id}")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            seen.add(request.request_id)
            requests.append(request)
    if not requests:
        raise ValueError("trace 不能是空的")
    # 同時間保留來源順序；保留第一筆原始 offset，不偷偷扣掉最早時間。
    return sorted(requests, key=lambda r: r.arrival_s)
