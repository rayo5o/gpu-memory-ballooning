"""啟動 router。

用法：
  python3 -m router --endpoints <launch.py 寫出的 endpoints.json> --policy paper --out-dir <輸出資料夾>
router 會寫出 <輸出資料夾>/endpoints.json（每個模型的網址都指向 router），把它交給重播程式的 --endpoints。
超賣實驗（#100）再加 --usable-gib、--overhead-gib：喚醒前先看記憶體放不放得下，放不下就讓位，見 policies.py。
再加 --max-awake-s（#112）：連續醒著超過這麼多秒、同卡有模型在等，就換人。
--policy heat --heat-threshold T（#150）：睡著的模型熱度超過醒著的 (1 + T) 倍就換人，見 router/README.md。
endpoints.json 裡標了 asleep 的模型（launch.py 的 sleep_after_start），router 一開始就當它在睡。
endpoints.json 裡有 backup_of 的是另一張卡上的備份（#114），只有 --policy paper 會用它搬卡；--migration-threshold 見 README。
--reject-after-s：請求在 router 等超過這麼多秒還沒送進 vLLM，就回 503（太忙）。
--wake-margin-gib（#173）：喚醒前看卡上實際剩多少記憶體，要有「權重 + 這麼多 GiB」才叫醒，不夠先叫同卡模型還快取，還不夠就稍後再試。
--idle-release-s（#173）：醒著的模型閒置超過這麼多秒，叫它還一次快取。這兩項都要模型帶 --worker-extension-cls mem_ext.MemExt。
"""

import argparse
import asyncio
import json
from pathlib import Path

from aiohttp import web

from .policies import MemoryBudget, ModelSpec, make_policy
from .server import Router

GiB = 1024 ** 3

# 權重大小與每個 token 的 KV 大小由 Qwen2.5 的 config 算出（bf16，層數 × KV head × head 維度 × K、V 兩份 × 2 bytes）。
# prefill 速度都是 RTX 5090 上的實測值（單一請求、時間對輸入長度的迴歸斜率）：
# 3B、7B 來自 #102 oversub-prep，0.5B、1.5B 來自 #170 prefill-small
MODEL_TABLE = {
    "Qwen/Qwen2.5-0.5B-Instruct": (0.92 * GiB, 24 * 2 * 64 * 2 * 2, 224000),
    "Qwen/Qwen2.5-1.5B-Instruct": (2.88 * GiB, 28 * 2 * 128 * 2 * 2, 75600),
    "Qwen/Qwen2.5-3B-Instruct": (5.75 * GiB, 36 * 2 * 128 * 2 * 2, 34800),
    "Qwen/Qwen2.5-7B-Instruct": (14.2 * GiB, 28 * 4 * 128 * 2 * 2, 16000),
}


def load_specs(endpoints: dict) -> tuple[list[ModelSpec], dict[str, str], dict[str, str]]:
    """回傳模型、每個模型目前的網址、備份的網址。備份要跟本尊同一個模型、不同張卡，每個模型最多一份。"""
    primary = {m["name"]: m for m in endpoints["models"] if not m.get("backup_of")}
    backup = {}
    for m in endpoints["models"]:
        owner = m.get("backup_of")
        if not owner:
            continue
        if owner not in primary or owner in backup:
            raise ValueError(f"{m['name']} 的 backup_of 要指向一個還沒有備份的模型：{owner}")
        if m["model"] != primary[owner]["model"] or int(m["gpu"]) == int(primary[owner]["gpu"]):
            raise ValueError(f"{m['name']} 要跟 {owner} 同一個模型、放在不同張卡")
        backup[owner] = m
    specs = []
    for name, m in primary.items():
        weight, kv, prefill = MODEL_TABLE[m["model"]]
        backup_gpu = int(backup[name]["gpu"]) if name in backup else None
        specs.append(ModelSpec(name, int(m["gpu"]), int(weight), kv, prefill, backup_gpu))
    return specs, {n: m["url"] for n, m in primary.items()}, {n: m["url"] for n, m in backup.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoints", type=Path, required=True)
    ap.add_argument("--policy", choices=["naive", "heat", "paper", "author"], required=True)
    ap.add_argument("--heat-threshold", type=float,
                    help="heat 用（#150）：睡著的模型熱度要比醒著的高出幾成才換人，0.2 表示高出 20%%")
    ap.add_argument("--ttft-slo-s", type=float, default=2)
    ap.add_argument("--usable-gib", type=float, help="超賣用：每張卡給醒著的模型用多少 GiB（權重 + 固定開銷的加總上限）")
    ap.add_argument("--overhead-gib", type=float, default=1.0, help="超賣用：每個醒著的模型在權重以外固定佔多少 GiB")
    ap.add_argument("--max-awake-s", type=float, help="超賣用：每個模型連續醒著最多幾秒，超過且同卡有模型在等就換人（#112）")
    ap.add_argument("--migration-threshold", type=float, default=0,
                    help="搬卡用（#114）：Algorithm 1 的搬移門檻，新卡的 KVPR 要比原卡低超過這個值才搬")
    ap.add_argument("--reject-after-s", type=float, help="請求在 router 等超過這麼多秒還沒送出就回 503（#114）")
    ap.add_argument("--wake-margin-gib", type=float,
                    help="#173：喚醒前卡上實際要剩「權重 + 這麼多 GiB」才叫醒；不給就不看實際記憶體")
    ap.add_argument("--wake-retry-s", type=float, default=1.0, help="#173：實際放不下、喚醒延後時，隔多久再試")
    ap.add_argument("--idle-release-s", type=float, help="#173：醒著的模型閒置超過這麼多秒就叫它還快取；不給就不還")
    ap.add_argument("--port", type=int, default=18200)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    endpoints = json.loads(args.endpoints.read_text(encoding="utf-8"))
    specs, backends, backups = load_specs(endpoints)
    routed = {"mode": f"router-{args.policy}", "models": [
        {"name": s.name, "gpu": s.gpu, "url": f"http://127.0.0.1:{args.port}"} for s in specs]}
    memory = None
    if args.usable_gib is not None:
        memory = MemoryBudget(int(args.usable_gib * GiB), int(args.overhead_gib * GiB), args.max_awake_s)
    policy = make_policy(args.policy, specs, args.ttft_slo_s, memory, migration_threshold=args.migration_threshold,
                         heat_threshold=args.heat_threshold)
    for m in endpoints["models"]:
        if not m.get("backup_of"):
            policy.awake[m["name"]] = not m.get("asleep", False)
    if args.wake_margin_gib is not None and memory is None:
        ap.error("--wake-margin-gib 要搭配 --usable-gib：沒有預算時請求一到就喚醒，不會延後")
    router = Router(policy, backends, args.out_dir / "events.jsonl", backups=backups,
                    reject_after_s=args.reject_after_s, idle_release_s=args.idle_release_s,
                    wake_retry_s=args.wake_retry_s,
                    wake_margin_bytes=None if args.wake_margin_gib is None else int(args.wake_margin_gib * GiB))
    asyncio.run(serve(router, args.port, args.out_dir / "endpoints.json", routed))


async def serve(router: Router, port: int, endpoints_out: Path, routed: dict) -> None:
    runner = web.AppRunner(router.app())
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    # 開始收請求後才寫 endpoints.json，外面看到這個檔就代表 router 已經就緒
    endpoints_out.write_text(json.dumps(routed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"router 就緒：{routed['mode']}，port {port}，{len(routed['models'])} 個模型", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    main()
