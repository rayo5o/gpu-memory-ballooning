"""demo 的即時畫面：左邊單純隨用隨借、右邊照熱度讓位，同一份流量同時跑。

讀的檔案都在 run 資料夾（demo.sh 寫的）：
  trace.jsonl              流量（583 個請求）
  traffic_start            流量開始的 Unix 時間；還沒到就顯示倒數
  gpus.env                 兩邊的卡號與 UUID（顯示記憶體用）
  <side>/endpoints.json    launch.py 寫的，拿模型大小
  <side>/router/events.jsonl   router 的決策：叫醒、休眠、讓位
  <side>/replay/requests.jsonl 每做完一個請求一行，算準時與超時
  <side>/replay.done       replay 結束時 demo.sh 寫的
兩邊都結束後切到結果畫面，然後結束。

用法：python3 demo/live.py <run 資料夾> [--fake]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

TIME_SCALE = 0.25  # 4 倍速
TTFT_SLO_S = 2.0
MODELS = ["large-1", "large-2", "small-1", "small-2"]
SIDES = {
    "naive": ("左：單純隨用隨借", "放不下時，只讓手上沒事的模型去睡", "34"),
    "heat": ("右：照熱度讓位（門檻 50%）", "睡著的模型熱度比醒著的高 50% 以上，醒著的就讓位", "32"),
}
# 原實驗 GPU 1 的結果（#110、#152 各 3 輪，3 輪完全相同）
ORIGINAL = {"naive": (277, 583, 6, 262), "heat": (420, 583, 170, 262)}

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
YELLOW, RED, CYAN = "\033[33m", "\033[31m", "\033[36m"


def wlen(s: str) -> int:
    n, esc = 0, False
    for ch in s:
        if ch == "\033":
            esc = True
        elif esc:
            esc = ch != "m"
        else:
            n += 2 if unicodedata.east_asian_width(ch) in "WF" else 1
    return n


def fit(s: str, w: int) -> str:
    """裁到 w 格寬（中文算 2 格），不足補空白。"""
    out, n, esc = [], 0, False
    for ch in s:
        if ch == "\033":
            esc = True
            out.append(ch)
            continue
        if esc:
            out.append(ch)
            esc = ch != "m"
            continue
        cw = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
        if n + cw > w:
            break
        out.append(ch)
        n += cw
    return "".join(out) + RESET + " " * (w - n)


def rfit(s: str, w: int) -> str:
    """靠右對齊到 w 格寬。"""
    return " " * max(0, w - wlen(s)) + s


def bar(frac: float, w: int, color: str = "") -> str:
    frac = max(0.0, min(1.0, frac))
    full = round(frac * w)
    return color + "█" * full + RESET + DIM + "░" * (w - full) + RESET


def read_lines(path: Path, cache: dict) -> list:
    """只讀新增的部分（檔案一直在長）。"""
    if not path.exists():
        return cache.setdefault(path, [])
    rows = cache.setdefault(path, [])
    pos_key = (path, "pos")
    with path.open("rb") as f:
        f.seek(cache.get(pos_key, 0))
        data = f.read()
    end = data.rfind(b"\n") + 1  # 最後一行還沒寫完就留到下次
    cache[pos_key] = cache.get(pos_key, 0) + end
    for line in data[:end].decode("utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class GpuMemory(threading.Thread):
    def __init__(self, uuids: dict):
        super().__init__(daemon=True)
        self.uuids, self.mem = uuids, {}

    def run(self):
        while True:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                for line in out.splitlines():
                    uuid, used, total = [x.strip() for x in line.split(",")]
                    for side, u in self.uuids.items():
                        if u == uuid:
                            self.mem[side] = (int(used) / 1024, int(total) / 1024)
            except Exception:
                pass
            time.sleep(1)


class Side:
    def __init__(self, run: Path, name: str):
        self.dir, self.name = run / name, name
        self.cache = {}
        self.state = {m: "睡著" for m in MODELS}
        self.events_seen = 0
        self.log = []  # (秒, 文字, 顏色)
        self.epoch = None
        self.last_swap = None
        eps = json.loads((self.dir / "endpoints.json").read_text(encoding="utf-8"))["models"]
        self.size = {m["name"]: ("7B" if "7B" in m["model"] else "3B") for m in eps}

    def update(self, t0: float):
        events = read_lines(self.dir / "router/events.jsonl", self.cache)
        for e in events[self.events_seen:]:
            kind = e["event"]
            if kind == "start":
                self.epoch = e["epoch"]
                continue
            if self.epoch is None:
                continue
            t = self.epoch + e["t"] - t0
            if kind == "wake":
                if e.get("ok"):
                    self.state[e["model"]] = "醒著"
                    self.log.append((t, f"{e['model']} 醒來，叫醒花 {e['seconds']:.2f} 秒", ""))
                else:
                    self.log.append((t, f"{e['model']} 叫醒失敗", RED))
            elif kind == "sleep":
                if e.get("ok"):
                    self.state[e["model"]] = "睡著"
                    self.log.append((t, f"{e['model']} 去睡了", DIM))
            elif kind == "make_room":
                w, evict = e["wake"], e["evict"]
                self.state[w] = "叫醒中"
                pre = e.get("preempted", [])
                for o in evict:
                    self.state[o] = "讓位中" if o in pre else "去睡中"
                if pre and "heat" in e:
                    h = e["heat"]
                    p = pre[0]
                    if h[w] > h[p]:  # 真的是因為 w 比較熱才換
                        self.log.append((t, f"熱度 {w} {h[w]:.0f} > {p} {h[p]:.0f}，{p} 讓位給 {w}", YELLOW + BOLD))
                        self.last_swap = (t, p, w)
                    else:  # p 先前為了更熱的模型被暫停，做完手上的請求後空出位置，先給了 w
                        self.log.append((t, f"{p} 先前已被暫停，空出的位置先給 {w}", YELLOW))
                else:
                    idle = "、".join(evict)
                    self.log.append((t, f"要叫醒 {w}，先讓閒著的 {idle} 去睡", DIM))
            elif kind in ("upstream_error", "reject"):
                self.log.append((t, f"{e.get('model', '')} 出錯：{kind}", RED))
        self.events_seen = len(events)
        self.done_rows = read_lines(self.dir / "replay/requests.jsonl", self.cache)

    def counts(self):
        ok, late = {m: 0 for m in MODELS}, {m: 0 for m in MODELS}
        for r in self.done_rows:
            good = r["status"] == "ok" and r.get("ttft_from_arrival_s") is not None \
                and r["ttft_from_arrival_s"] <= TTFT_SLO_S
            (ok if good else late)[r["model"]] += 1
        return ok, late

    def finished(self, total: int) -> bool:
        return (self.dir / "replay.done").exists() or len(self.done_rows) >= total


def panel(side: Side, w: int, elapsed: float, arrivals: dict, total: int, mem) -> list:
    title, desc, color = SIDES[side.name]
    c = f"\033[{color}m"
    ok, late = side.counts()
    lines = [c + BOLD + " " + title + RESET, " " + DIM + desc + RESET, ""]
    if mem:
        used, cap = mem
        lines.append(f" 顯示卡記憶體 {bar(used / cap, max(10, w - 32), c)} {used:4.1f} / {cap:.1f} GB")
    else:
        lines.append(" 顯示卡記憶體（筆電測試，沒有數據）")
    lines += ["", BOLD + " " + fit("模型", 9) + fit("大小", 6) + fit("狀態", 8)
              + "".join(rfit(h, 8) for h in ("已到", "準時", "超時")) + rfit("還沒做完", 11) + RESET]
    for m in MODELS:
        arrived = sum(1 for a in arrivals[m] if a <= elapsed)
        pending = arrived - ok[m] - late[m]
        st = side.state[m]
        st_c = c + BOLD if st == "醒著" else (YELLOW if st in ("叫醒中", "讓位中") else DIM)
        pend_c = RED + BOLD if pending >= 20 else ""
        lines.append(" " + fit(m, 9) + fit(side.size.get(m, ""), 6) + st_c + fit(st, 8)
                     + "".join(rfit(str(v), 8) for v in (arrived, ok[m], late[m]))
                     + pend_c + rfit(str(pending), 11) + RESET)
    good = sum(ok.values())
    lines += ["", BOLD + f" 2 秒內出第一個字（準時）：{c}{good:>4}{RESET}{BOLD} / {total} 個請求" + RESET,
              " " + bar(good / total, w - 3, c), ""]
    if side.name == "heat":
        if side.last_swap:
            t, p, wk = side.last_swap
            lines.append(YELLOW + BOLD + f" 第 {t:.0f} 秒照熱度換人：{p} 讓位，{wk} 醒來" + RESET)
        else:
            lines.append(DIM + " 還沒有照熱度換過人" + RESET)
    else:
        lines.append(DIM + " 這種做法不會叫手上有請求的模型讓位" + RESET)
    lines += ["", " 發生了什麼（秒數從流量開始算）："]
    return lines


def render(sides, arrivals, total, t0, mem, fake):
    cols, rows = shutil.get_terminal_size((160, 45))
    w = (cols - 3) // 2
    now = time.time()
    elapsed = now - t0
    send_s = max(a for v in arrivals.values() for a in v)
    if elapsed < 0:
        head = f"流量 {-elapsed:4.1f} 秒後開始"
    else:
        head = f"流量第 {min(elapsed, 999):5.1f} 秒  {bar(elapsed / send_s, 30, CYAN)}  {send_s:.0f} 秒內送完 {total} 個請求"
    out = [BOLD + fit(" GPU4 實機：兩張 RTX 5090，每張卡塞 2 個 7B + 2 個 3B（權重 40 GB > 卡的 32 GB），一定有模型得睡", cols)
           + RESET,
           " " + head + DIM + "    同一份真實流量（原本送到 GPU 1 的請求），4 倍速，同時送進左右兩邊" + RESET,
           "─" * cols]
    panels = [panel(s, w, max(elapsed, 0), arrivals, total, None if fake else mem.get(s.name)) for s in sides]
    log_rows = max(3, rows - len(out) - max(len(p) for p in panels) - 1)
    for p, s in zip(panels, sides):
        recent = s.log[-log_rows:]
        for t, text, color in recent:
            when = "準備" if t < 0 else f"{t:5.1f}s"
            p.append(f" {color}{when:>6} {text}{RESET}")
    height = max(len(p) for p in panels)
    for i in range(height):
        left = panels[0][i] if i < len(panels[0]) else ""
        right = panels[1][i] if i < len(panels[1]) else ""
        out.append(fit(left, w) + " │ " + fit(right, w))
    sys.stdout.write("\033[H" + "\n".join(fit(line, cols) for line in out[:rows - 1]) + "\033[J")
    sys.stdout.flush()


def final(sides, total):
    cols, _ = shutil.get_terminal_size((160, 45))
    res = {}
    for s in sides:
        ok, _ = s.counts()
        res[s.name] = (sum(ok.values()), ok["large-1"], sum(1 for r in s.done_rows if r["model"] == "large-1"))
    n, h = res["naive"], res["heat"]
    on, oh = ORIGINAL["naive"], ORIGINAL["heat"]

    def pct(a, b):
        return f"{a}/{b}（{a / b * 100:.1f}%）"

    def row(label, a, b, style=""):
        return "  " + fit(label, 22) + fit(a, 24) + style + fit(b, 24) + RESET

    lines = ["", BOLD + "  結果：2 秒內出第一個字的請求" + RESET, "",
             row("", "單純隨用隨借", "照熱度讓位"),
             row("這次現場跑的", pct(n[0], total), pct(h[0], total), BOLD),
             row("  其中 large-1", pct(n[1], n[2] or 1), pct(h[1], h[2] or 1), BOLD),
             row("原實驗（各 3 輪）", pct(on[0], on[1]), pct(oh[0], oh[1])),
             row("  其中 large-1", pct(on[2], on[3]), pct(oh[2], oh[3])),
             "", "  為什麼差這麼多：流量進行到 60 秒之後，請求從 large-2 轉向 large-1。",
             "  單純做法只讓手上沒事的模型睡，large-2 一直有零星請求，所以從不讓位，large-1 只能排隊。",
             "  照熱度做法在第 76 秒左右看到 large-1 的熱度是 large-2 的兩倍多，叫 large-2 讓位。",
             "", DIM + "  限制：只有熱門模型換人時才有差。原實驗另一張卡上熱門模型沒換人，兩種做法都是 69% 左右。" + RESET,
             DIM + "  8 倍速時差距縮小到 3.9 個百分點，統計上分不出高下。" + RESET, ""]
    sys.stdout.write("\033[H\033[J" + "\n".join(fit(line, cols) for line in lines) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--fake", action="store_true", help="筆電測試：不查 nvidia-smi")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 筆電測試時預設是 cp950，印不出方塊字元
    run = args.run
    trace = [json.loads(line) for line in (run / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    arrivals = {m: sorted(r["arrival_s"] * TIME_SCALE for r in trace if r["model"] == m) for m in MODELS}
    total = len(trace)
    uuids = {}
    if not args.fake:
        env = dict(line.split("=", 1) for line in (run / "gpus.env").read_text().split() if "=" in line)
        uuids = {"naive": env["UUID_L"], "heat": env["UUID_R"]}
    mem = GpuMemory(uuids)
    if not args.fake:
        mem.start()
    sides = [Side(run, "naive"), Side(run, "heat")]
    sys.stdout.write("\033[?25l\033[H\033[J")  # 藏游標、清畫面
    try:
        while True:
            t0_path = run / "traffic_start"
            t0 = float(t0_path.read_text()) if t0_path.exists() else time.time() + 999
            for s in sides:
                s.update(t0)
            render(sides, arrivals, total, t0, mem.mem, args.fake)
            if all(s.finished(total) for s in sides):
                time.sleep(1.5)
                for s in sides:
                    s.update(t0)
                final(sides, total)
                break
            time.sleep(0.25)
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
