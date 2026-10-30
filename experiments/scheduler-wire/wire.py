"""在 4 張卡上接上排程器：先決定誰休眠，再把一份短流量送給醒著的模型。

權重用概略值（0.5B 約 1 GiB、1.5B 約 3 GiB），不是這次量到的數字。
每張卡先留 30 GiB 給 runtime，剩下的空間只夠小模型，所以排程器會讓大模型休眠。
"""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from replay.trace import load_trace
from scheduler import GPU, Model, Request, place_models
from scheduler.runtime import GpuQueue, VllmEngine, power_plan

GiB = 1024 ** 3
HERE = Path(__file__).resolve().parent


def sleeping(base_url: str) -> bool:
    with urllib.request.urlopen(base_url.rstrip("/") + "/is_sleeping", timeout=30) as response:
        return bool(json.load(response)["is_sleeping"])


def wait_until(base_url: str, want: bool, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if sleeping(base_url) == want:
                return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError(f"{base_url} 在 {timeout_s:.0f} 秒內沒有變成 sleeping={want}")


def chat(base_url: str, model: str, prompt: str, max_tokens: int) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.load(response)
    text = payload["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"{model} 沒有產生文字")
    return text


def wait_endpoints(proc: subprocess.Popen, path: Path, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"啟動程式結束了，結束碼 {proc.returncode}")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(2)
    raise RuntimeError("等不到 endpoints.json")


def main() -> int:
    out = Path(os.environ["RESULT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "launch.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "launch" / "launch.py"), str(HERE / "models.yaml"),
         "--out-dir", str(out), "--timeout", "900"],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        endpoints = wait_endpoints(proc, out / "endpoints.json", 2400)
        by_name = {item["name"]: item for item in endpoints["models"]}
        models = []
        for item in endpoints["models"]:
            large = item["name"].startswith("large")
            models.append(Model(
                item["name"], 3 * GiB if large else GiB,
                10 if large else 100, 65536, 0.05, item["gpu"],
            ))
        plan = place_models(models, [GPU(i, 32 * GiB, 30 * GiB) for i in range(4)])
        power = power_plan(models, plan)
        expected_wake = tuple(f"small-{i}" for i in range(4))
        if power.wake != expected_wake or len(power.sleep) != 4:
            raise RuntimeError(f"放置結果不如預期：wake={power.wake} sleep={power.sleep} unplaced={plan.unplaced}")

        engines = {name: VllmEngine(item["url"], timeout_s=300) for name, item in by_name.items()}
        for name in power.sleep:
            print(f"休眠 {name}", flush=True)
            engines[name].sleep()
        for name in power.sleep:
            wait_until(by_name[name]["url"], True, 180)
        for name in power.wake:
            print(f"確認 {name} 醒著", flush=True)
            try:
                engines[name].wake()
            except RuntimeError as exc:
                print(f"{name} 喚醒呼叫沒成功，改查狀態：{exc}", flush=True)
            wait_until(by_name[name]["url"], False, 180)

        prompts = {row.request_id: row for row in load_trace(HERE / "trace.jsonl")}
        queues = {gpu: GpuQueue() for gpu in range(4)}
        for row in prompts.values():
            gpu = by_name[row.model]["gpu"]
            queues[gpu].add(Request(
                row.request_id, row.model, row.arrival_s,
                row.prompt_tokens or 8, 2000, row.ttft_slo_s or 30,
            ))
        answers = []
        events = []
        for gpu, queue in queues.items():
            dispatched = queue.dispatch(0)
            events.extend(queue.events)
            if dispatched.deferred or not dispatched.accepted:
                raise RuntimeError(f"GPU {gpu} 沒有送出請求：deferred={dispatched.deferred}")
            for item in dispatched.accepted:
                row = prompts[item.request_id]
                print(f"送出 {item.request_id} -> {item.model_id}", flush=True)
                text = chat(by_name[item.model_id]["url"], item.model_id, row.prompt, row.max_tokens)
                answers.append({"request_id": item.request_id, "model": item.model_id, "gpu": gpu, "text": text})

        report = {
            "wake": list(power.wake),
            "sleep": list(power.sleep),
            "deferred": events,
            "answers": answers,
        }
        (out / "wire.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"4 張卡都回答了，結果在 {out / 'wire.json'}", flush=True)
        return 0
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
