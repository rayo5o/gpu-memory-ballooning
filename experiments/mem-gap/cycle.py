#!/usr/bin/env python3
"""照 #156 的情況反覆休眠、喚醒（issue #172）。模型由 launch/launch.py 開好、全部睡著之後才執行。

第 0 圈：什麼都不做，閒置 --idle 秒，記下「剛開好、全部睡著」時的狀態。
第 1 到 --cycles 圈，每圈輪流用一組 3B 與 7B（第 1 圈 small-1、large-1，第 2 圈 small-0、large-0 ……），
同卡的另一組一直睡著，跟 #156 的 router 一樣輪流換人醒著：
  1. 喚醒 3B
  2. stress 組：用 vllm bench serve 壓測 3B（400 個請求、每秒 40 個，跟 #78 相同）
     control 組：只送 5 個短請求，確認它能回應
  3. 閒置 5 秒 → 記下 3B 醒著時的狀態（checkpoint small_awake）
  4. 3B 還醒著時喚醒 7B，也就是 #156 爆記憶體的那一步
  5. 送 5 個短請求給 7B，閒置 5 秒 → 記下兩個都醒著時的狀態（checkpoint both_awake）
  喚醒失敗但程式沒掛（例如 wake_up 回 CUDA out of memory）時，跳過對它送請求，其餘照做；
  checkpoint 會帶 small_ok、large_ok 標出這圈的喚醒有沒有成功。
  6. 兩個都叫去休眠，閒置 --idle 秒 → 記下全部睡著時的狀態（checkpoint asleep）
「全部睡著」時的差額每圈都量一次，越積越多就代表休眠沒還乾淨（成員的預期），持平就代表猜錯。

每個動作寫一行 json 到 events.jsonl：{"t", "cycle", "event", ...}。checkpoint 時也問每個模型的 PyTorch 留了多少
（mem_ext.py 的 mem_stats），寫在同一行的 torch 欄位。任何一個模型掛掉就記 died 並以 3 結束，不再繼續。
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SHORT_REQUESTS = 5
SHORT_TIMEOUT_S = 30  # job 92598 用 120 秒，叫不醒的模型每個請求都等滿，一圈拖到 11 分鐘


class Driver:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out_dir)
        eps = json.loads(Path(args.endpoints).read_text(encoding="utf-8"))["models"]
        self.eps = {m["name"]: m for m in eps}
        self.events = open(self.out / "events.jsonl", "a", encoding="utf-8", buffering=1)
        self.cycle = 0

    def log(self, event: str, **kw) -> None:
        row = {"t": round(time.time(), 3), "cycle": self.cycle, "event": event, **kw}
        self.events.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{time.strftime('%T')}] 第 {self.cycle} 圈 {event} {kw if kw else ''}", flush=True)

    def post(self, name: str, path: str, body: dict | None = None, timeout: float = 120) -> tuple[bool, str]:
        data = json.dumps(body).encode() if body is not None else b""
        req = urllib.request.Request(f"{self.eps[name]['url']}{path}", data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status < 300, r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            return False, f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
        except OSError as e:
            return False, f"{type(e).__name__}: {e}"

    def alive(self) -> list[str]:
        dead = []
        for name, m in self.eps.items():
            try:
                os.kill(m["pid"], 0)
            except ProcessLookupError:
                dead.append(name)
            except PermissionError:
                pass
        return dead

    def check_alive(self) -> None:
        dead = self.alive()
        if dead:
            self.log("died", models=dead)
            sys.exit(3)

    def power(self, name: str, action: str) -> bool:
        path = "/wake_up" if action == "wake" else "/sleep?level=1"
        start = time.time()
        ok, text = self.post(name, path)
        self.log(action, model=name, ok=ok, seconds=round(time.time() - start, 3), **({} if ok else {"error": text}))
        return ok

    def short_requests(self, name: str) -> None:
        good = 0
        err = ""
        for _ in range(SHORT_REQUESTS):
            ok, text = self.post(name, "/v1/completions", {"model": name, "prompt": "Hello", "max_tokens": 16},
                                 timeout=SHORT_TIMEOUT_S)
            good += ok
            err = err or ("" if ok else text)
        self.log("short", model=name, ok=good, failed=SHORT_REQUESTS - good, **({"error": err} if err else {}))

    def stress(self, name: str) -> None:
        tag = f"bench-c{self.cycle}"
        cmd = ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", self.eps[name]["url"],
               "--model", self.eps[name]["model"], "--served-model-name", name,
               "--dataset-name", "random", "--random-input-len", "1024", "--random-output-len", "256",
               "--ignore-eos", "--num-prompts", str(self.args.prompts), "--request-rate", str(self.args.rate),
               "--save-result", "--result-dir", str(self.out), "--result-filename", f"{tag}.json"]
        self.log("stress_start", model=name)
        with open(self.out / f"{tag}.log", "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        self.log("stress_end", model=name, returncode=rc)

    def checkpoint(self, name: str, **wake_ok) -> None:
        torch = {}
        for m in self.eps:
            ok, text = self.post(m, "/collective_rpc", {"method": "mem_stats"}, timeout=30)
            try:
                torch[m] = json.loads(text)["results"][0] if ok else {"error": text[:200]}
            except (ValueError, KeyError, IndexError, TypeError):
                torch[m] = {"error": text[:200]}
        self.log("checkpoint", name=name, **wake_ok, torch=torch)

    def run(self) -> None:
        self.log("idle")
        time.sleep(self.args.idle)
        self.checkpoint("asleep")
        for self.cycle in range(1, self.args.cycles + 1):
            pair = self.cycle % 2
            small, large = f"small-{pair}", f"large-{pair}"
            # 喚醒失敗（例如爆記憶體但程式沒掛）也照樣往下走：跳過對它送請求，但照常休眠、量記憶體，
            # 才看得到喚醒失敗時拿到一半的記憶體有沒有還回去（job 92598 發現的線索）
            small_ok = self.power(small, "wake")
            self.check_alive()
            if small_ok and self.args.arm == "stress":
                self.stress(small)
            elif small_ok:
                self.short_requests(small)
            self.check_alive()
            time.sleep(5)
            self.checkpoint("small_awake", small_ok=small_ok)
            large_ok = self.power(large, "wake")
            time.sleep(2)  # 爆記憶體時程式要一下子才會結束
            self.check_alive()
            if large_ok:
                self.short_requests(large)
            self.check_alive()
            time.sleep(5)
            self.checkpoint("both_awake", small_ok=small_ok, large_ok=large_ok)
            self.power(large, "sleep")
            self.power(small, "sleep")
            self.check_alive()
            time.sleep(self.args.idle)
            self.checkpoint("asleep")
        self.log("done")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoints", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--arm", choices=["stress", "control"], required=True)
    p.add_argument("--cycles", type=int, default=8)
    p.add_argument("--idle", type=float, default=10, help="全部睡著後等幾秒再記錄")
    p.add_argument("--prompts", type=int, default=400)
    p.add_argument("--rate", type=float, default=40)
    Driver(p.parse_args()).run()


if __name__ == "__main__":
    main()
