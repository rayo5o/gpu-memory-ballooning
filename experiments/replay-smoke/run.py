"""重播器的真實 CLI 驗收；mock 可在筆電跑，gpu 只在已分配一張卡的 Slurm job 跑。"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from replay.mock_server import create_app  # noqa: E402

MODELS = {"small-0": "Qwen/Qwen2.5-0.5B-Instruct", "large-0": "Qwen/Qwen2.5-1.5B-Instruct"}
ROUNDS = 3


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


async def identities(session, endpoints):
    found = {}
    for item in endpoints["models"]:
        async with session.get(item["url"] + "/v1/models", timeout=aiohttp.ClientTimeout(total=5)) as response:
            response.raise_for_status()
            ids = [model["id"] for model in (await response.json())["data"]]
        if ids != [item["name"]]:
            raise RuntimeError(f"endpoint 模型不符：{item['name']} != {ids}")
        found[item["name"]] = ids
    return found


async def start_mock(name):
    @web.middleware
    async def require_model(request, handler):
        if request.method == "POST" and (await request.json()).get("model") != name:
            return web.json_response({"error": "模型名稱不符"}, status=404)
        return await handler(request)

    app = create_app(.02)
    app.middlewares.append(require_model)
    async def models(request):
        return web.json_response({"data": [{"id": name}]})
    app.router.add_get("/v1/models", models)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


async def cli_round(out, endpoints, index, processes):
    folder = out / f"round-{index}"
    with (out / f"round-{index}.log").open("w", encoding="utf-8") as log:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "replay", "--trace", str(HERE / "trace.jsonl"),
            "--endpoints", str(endpoints), "--out-dir", str(folder),
            "--max-inflight", "16", "--timeout-s", "60", "--ignore-eos",
            cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 90
            while proc.returncode is None:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("重播時模型服務中途結束")
                if time.monotonic() > deadline:
                    raise TimeoutError("重播程序超過 90 秒")
                try:
                    await asyncio.wait_for(proc.wait(), timeout=.25)
                except asyncio.TimeoutError:
                    continue
            if proc.returncode != 0:
                raise RuntimeError(f"重播第 {index} 輪失敗，退出碼 {proc.returncode}")
            return proc.returncode
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 5)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()


async def run(args):
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"backend": args.backend, "rounds": [], "complete": False,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "models": [],
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES") if args.backend == "gpu" else None}
    processes, logs, runners = [], [], []
    endpoints = {"mode": args.backend, "models": []}
    try:
        if args.backend == "gpu":
            if not report["slurm_job_id"] or os.name != "posix":
                raise RuntimeError("gpu 驗收只接受 Slurm 已分配的 Linux job；不在筆電占用 GPU")
            import torch
            import importlib.metadata
            from huggingface_hub import snapshot_download
            if torch.cuda.device_count() != 1:
                raise RuntimeError("此驗收必須只看得到 Slurm 分配的一張 GPU")
            report["gpu"] = {"name": torch.cuda.get_device_name(0), "torch": torch.__version__,
                             "cuda": torch.version.cuda, "vllm": importlib.metadata.version("vllm")}
            report["gpu"]["driver_query"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=True, timeout=10,
            ).stdout.strip()
            # 不重寫 CUDA_VISIBLE_DEVICES：0 指的是 Slurm 配給此 job 的邏輯 GPU。
            env = dict(os.environ, ENABLE_KVCACHED="false", HF_HUB_OFFLINE="1")
            env.pop("KVCACHED_AUTOPATCH", None)
            base_port = 20000 + int(report["slurm_job_id"]) % 400 * 100
        async with aiohttp.ClientSession(trust_env=False) as session:
            for index, (name, model) in enumerate(MODELS.items()):
                if args.backend == "mock":
                    runner, port = await start_mock(name)
                    runners.append(runner)
                    info = {"name": name, "source": "mock"}
                else:
                    resolved = snapshot_download(model, local_files_only=True)
                    port = base_port + index
                    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                               "--model", resolved, "--host", "127.0.0.1", "--port", str(port),
                               "--served-model-name", name, "--gpu-memory-utilization", "0.30",
                               "--max-model-len", "1024", "--max-num-seqs", "16", "--enforce-eager",
                               "--no-enable-prefix-caching"]
                    info = {"name": name, "source": model, "resolved_path": resolved,
                            "revision": Path(resolved).name, "command": command}
                    log = (out / f"server_{name}.log").open("w", encoding="utf-8")
                    logs.append(log)
                    proc = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                    processes.append(proc)
                endpoint = {"name": name, "url": f"http://127.0.0.1:{port}"}
                endpoints["models"].append(endpoint)
                report["models"].append(info)
                deadline = time.monotonic() + 300
                while True:
                    if any(p.poll() is not None for p in processes):
                        raise RuntimeError(f"{name} 模型服務啟動失敗，見 server log")
                    try:
                        await identities(session, {"models": [endpoint]})
                        break
                    except (aiohttp.ClientError, asyncio.TimeoutError):
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"{name} 在 300 秒內未就緒")
                        await asyncio.sleep(1)
                print(f"{args.backend}: {name} 已就緒", flush=True)
            write_json(out / "endpoints.json", endpoints)
            for index in range(1, ROUNDS + 1):
                result = await cli_round(out, out / "endpoints.json", index, processes)
                ids = await identities(session, endpoints)
                alive = all(p.poll() is None for p in processes)
                if not alive:
                    raise RuntimeError("重播結束後有模型服務中途結束")
                report["rounds"].append({"round": index, "exit_code": result,
                                         "servers_alive": alive, "model_ids": ids})
                print(f"{args.backend}: 第 {index} 輪 CLI 成功", flush=True)
            report["complete"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # 只關閉本次啟動的 process groups，保留共用環境與其他 job。
        for proc in processes:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc in processes:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        for log in logs:
            log.close()
        for runner in runners:
            await runner.cleanup()
        write_json(out / "run.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "gpu"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
