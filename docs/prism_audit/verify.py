"""以固定上游版本的原始方法核對文件中的 CPU 反例；不啟動服務或 GPU。

只載入指定類別的 AST，保留方法本文，略過會載入 CUDA / Redis 的 imports。
替身僅提供時鐘、請求、佇列、可用顯存與 GlobalPolicy 基底。
這是行為稽核，不能代替完整服務的整合或效能驗證。
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import enum
import hashlib
import heapq
import itertools
import json
import logging
import re
import subprocess
import sys
import threading
import types
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace


REVISION = "595ec1f170e75a43897a7a2ad58ac5a9820aa2e8"
ROOT = "python/sglang/multi_model/"
SCHEDULING = ROOT + "scheduling/"
PAPER_SHA256 = "b2af6f908a07adbb037c0dc14ccebfa51b7635c2ec614f1a0d39d8eea4017347"


def git_source(repo: Path, path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), "show", f"{REVISION}:{path}"],
        check=True, capture_output=True,
    ).stdout


def load_classes(namespace: dict, source: str, filename: str, names: list[str]):
    tree = ast.parse(source, filename=filename)
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f"類別不齊全：{filename}")
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(module, filename, "exec"), namespace)


def request(rid="r", model="m", prompt_len=1024, arrival_time=0.0, slo=2.0):
    return SimpleNamespace(
        rid=rid, model=model, prompt_len=prompt_len, arrival_time=arrival_time,
        slo=slo, remaining_time_budget=slo,
    )


class Queue:
    def __init__(self, requests=(), last_arrival=990.0):
        self.running_reqs = []
        self.waiting_reqs = deque(requests)
        self.last_arrival = last_arrival

    def get_num_waiting_reqs(self):
        return len(self.waiting_reqs)

    def get_num_running_reqs(self):
        return len(self.running_reqs)

    def get_last_arrival_time(self):
        return self.last_arrival


def maximum_on_time_subsets(requests, speed, now):
    """小輸入窮舉：獨立核對已到達、固定成本、單機 snapshot 的最佳集合。"""
    feasible = []
    for size in range(len(requests) + 1):
        for subset in itertools.combinations(requests, size):
            clock = now
            for req in sorted(subset, key=lambda r: r.arrival_time + r.slo):
                clock += req.prompt_len / speed
                if clock > req.arrival_time + req.slo:
                    break
            else:
                feasible.append(sorted(r.rid for r in subset))
    maximum = max(map(len, feasible))
    return sorted(s for s in feasible if len(s) == maximum)


def verify(repo: Path):
    blobs = {}

    def source(path):
        if path not in blobs:
            blobs[path] = git_source(repo, path)
        return blobs[path].decode("utf-8")

    module = types.ModuleType("prism_audit_pinned_classes")
    sys.modules[module.__name__] = module
    ns = vars(module)
    clock = SimpleNamespace(now=1000.0)
    ns.update(
        dataclasses=dataclasses, enum=enum, heapq=heapq, logging=logging,
        threading=threading, defaultdict=defaultdict, deque=deque, ABC=ABC,
        abstractmethod=abstractmethod, GlobalPolicy=object,
        time=SimpleNamespace(time=lambda: clock.now),
        logger=logging.getLogger("prism-audit"),
        get_available_gpu_memory=lambda device, gpu_id: 80.0,
    )
    for filename, names in [
        ("state.py", ["ModelState"]),
        ("action.py", ["BaseAction", "ActivateAction", "DeactivateAction", "ResizeAction"]),
        ("policy/simple_global.py", ["RequestViolationTracker", "RequestMemoryTracker",
                                     "ModelRequestTracker", "SimpleGlobalPolicy"]),
        ("gpu/request_queue.py", ["RequestWrapper", "RequestQueue"]),
        ("gpu/gpu_scheduler.py", ["GPUScheduler"]),
    ]:
        path = SCHEDULING + filename
        load_classes(ns, source(path), path, names)

    observations = []

    def record(probe_id, observed, expected):
        if observed != expected:
            raise AssertionError(f"{probe_id}: {observed!r} != {expected!r}")
        observations.append(dict(id=probe_id, observed=observed, expected=expected))

    def admit(reqs, available=0, backend=0, state="activated", allow=False):
        queue = ns["RequestQueue"]({r.model: 1 for r in reqs})
        queue.add_requests(reqs)
        models = {r.model for r in reqs}
        result = queue.admission_control(
            available, dict.fromkeys(models, backend), dict.fromkeys(models, state), allow
        )
        return {model: [r.rid for r in rows] for model, rows in result.items()}

    reqs = [request("long", prompt_len=4096, slo=2.0),
            request("short-1", slo=2.1), request("short-2", slo=2.2)]
    clock.now = 0.0
    record("L01_priority_vs_deadline_subset", {
        "upstream_admitted": admit(reqs),
        "optimal_subsets_at_now_0_speed_2048_tokens_per_second":
            maximum_on_time_subsets(reqs, speed=2048, now=0),
    }, {"upstream_admitted": {"m": ["long", "short-1", "short-2"]},
        "optimal_subsets_at_now_0_speed_2048_tokens_per_second": [["short-1", "short-2"]]})
    clock.now = 1000.0
    record("L02_negative_available_memory", admit([request()], available=-1), {"m": ["r"]})
    record("L03_backend_threshold_boundary", {
        "backend_10": admit([request()], backend=10),
        "backend_11": admit([request()], backend=11),
    }, {"backend_10": {"m": ["r"]}, "backend_11": {}})
    record("L04_backend_snapshot_not_a_batch_cap",
           len(admit([request(str(i)) for i in range(20)])["m"]), 20)
    record("L05_past_deadline_still_forwarded",
           admit([request(arrival_time=0, slo=1)]), {"m": ["r"]})
    costs = []
    for length in [64, 1024, 8192]:
        req = request(prompt_len=length)
        costs.append(round(req.arrival_time + req.slo - ns["RequestWrapper"](req).priority, 6))
    record("L06_fixed_prefill_cost_seconds", costs, [0.2, 0.5, 2.0])

    # 使用純資料替身呼叫未綁定的原方法，避免觸發 GPU scheduler 的 destructor。
    scheduler = SimpleNamespace()
    sent = []
    scheduler.server_args = SimpleNamespace(backend_generate_request_key_prefix="backend")
    scheduler.redis_client = SimpleNamespace(send_pyobj=lambda *, key, obj: sent.append(obj.rid))
    # 此處從同一上游方法取得實際 Redis 呼叫的順序，沒有模擬引擎執行順序。
    ns["GPUScheduler"]._send_to_backend_queue(
        scheduler, {"a": [request("a1", "a"), request("a3", "a")],
                    "b": [request("b2", "b")]}
    )
    record("L07_grouped_backend_dispatch", sent, ["a1", "a3", "b2"])

    def policy(names=("a", "b"), weights=(1.0, 1.0)):
        return ns["SimpleGlobalPolicy"](
            2, 80.0, {name: {"model_size": weight} for name, weight in zip(names, weights)}, 4
        )

    queues = {"a": Queue([request("a1"), request("a2")]),
              "b": Queue([request(str(i)) for i in range(4)])}
    p = policy(weights=(10.0, 20.0))
    mapping = {0: ["a"], 1: ["b"]}
    value = p._calculate_memory_per_request(mapping, queues, {0: 1, 1: 2})
    record("G01_memory_per_outstanding_request", value, {0: (35.0, 2.0), 1: (15.0, 4.0)})
    p._calculate_memory_per_request(mapping, queues, {0: 70, 1: 60})
    record("G02_candidate_evaluation_appends_samples",
           len(p.model_request_tracker.model_request_history["a"]), 2)
    record("G03_two_idle_gpus_count_unstable",
           p._count_unstable_pairs({0: (80, 0), 1: (80, 0)}), 1)

    def instance(name, index, gpu_ids):
        return SimpleNamespace(model_name=name, instance_idx=index, gpu_ids=gpu_ids,
                               state=ns["ModelState"].ACTIVE)

    p = policy(names=("a",), weights=(1.0,))
    idle = p._check_idle_instance_eviction({"a": Queue([], last_arrival=0)},
                                          {0: [instance("a", 0, [0])], 1: []})
    record("G04_idle_eviction_without_pressure_input",
           {gpu: [inst.model_name for inst in rows] for gpu, rows in idle.items()}, {0: ["a"]})
    try:
        p._get_gpu_to_active_instances({"a": [instance("a", 0, [0, 1])]})
    except AssertionError:
        rejected = True
    else:
        rejected = False
    record("G05_active_tp_instance_hits_assertion", rejected, True)

    p = policy()
    queues = {name: Queue([request(f"{name}-{i}", name, arrival_time=990, slo=20)
                            for i in range(50)]) for name in ("a", "b")}
    states = {"a": [instance("a", 7, [1])], "b": [instance("b", 8, [1])]}
    actions = p.gen_actions(queues, states)
    record("G06_instance_index_used_as_source_gpu", [
        {"type": type(a).__name__, "model": a.model_name,
         "instance_idx": a.instance_idx, "gpu_id": a.gpu_id} for a in actions
    ], [{"type": "DeactivateAction", "model": "a", "instance_idx": 7, "gpu_id": 7},
        {"type": "ActivateAction", "model": "a", "instance_idx": 0, "gpu_id": 0}])

    tracker = ns["RequestViolationTracker"]()
    req = request()
    queue = {"m": Queue([req])}
    tracker.update_request_history(queue)
    once = tracker.get_model_violation_stats("m")
    tracker.update_request_history(queue)
    twice = tracker.get_model_violation_stats("m")
    req.remaining_time_budget = -1
    record("G07_violation_samples_and_mutable_history", {
        "one_poll": once, "two_polls": twice,
        "after_same_object_budget_changes": tracker.get_model_violation_stats("m"),
    }, {"one_poll": (0, 0.0, 1), "two_polls": (0, 0.0, 2),
        "after_same_object_budget_changes": (2, 1.0, 2)})

    # 確認文件的固定版本連結存在，且行號沒有超出該版本檔案。
    document = Path(__file__).resolve().parent.parent / "論文與程式差異.md"
    links = re.findall(
        r"https://github\.com/Multi-LLM/prism-research/blob/"
        + REVISION + r"/([^\s)#]+)#L(\d+)(?:-L(\d+))?",
        document.read_text(encoding="utf-8"),
    )
    if not links:
        raise AssertionError("文件沒有可驗證的固定版本行號連結")
    for path, start, end in links:
        length = len(source(path).splitlines())
        if not 1 <= int(start) <= int(end or start) <= length:
            raise AssertionError(f"文件行號無效：{path}:{start}-{end}")
    return {
        "upstream_revision": REVISION,
        "paper_sha256": PAPER_SHA256,
        "method": "pinned original class AST; mocked clock/requests/queues/GPU-memory query; no GPU or server",
        "document_source_links_checked": len(links),
        "source_manifest": {path: {"sha256": hashlib.sha256(blob).hexdigest(),
                                   "lines": len(blob.decode('utf-8').splitlines())}
                            for path, blob in sorted(blobs.items())},
        "probes_passed": len(observations),
        "observations": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="含固定 commit 的 prism-research clone")
    parser.add_argument("--output", type=Path, help="可選：寫出完整 JSON；否則輸出到 stdout")
    args = parser.parse_args()
    result = verify(args.upstream)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
        print(f"通過 {result['probes_passed']} 個 CPU 行為核對；已寫出 {args.output}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
