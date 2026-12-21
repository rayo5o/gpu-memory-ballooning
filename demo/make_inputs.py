"""產生 demo 用的流量檔和兩邊的模型設定。

流量：traces/real-4gpu.jsonl 裡原本送到 GPU 1 的請求（large-1、large-2、small-1、small-2，共 583 個），
TTFT 目標設成 2 秒，跟 #110、#152 一樣。
模型設定：照 experiments/main-oversub/models.yaml 裡 GPU 1 的 4 個模型，同樣的順序和參數，只把卡號換掉。

用法：python3 demo/make_inputs.py <repo 根目錄> <輸出資料夾> <左邊的卡號> <右邊的卡號>
"""
import json
import sys
from pathlib import Path

import yaml

GPU1_MODELS = ("large-1", "large-2", "small-1", "small-2")
TTFT_SLO_S = 2.0


def main() -> None:
    repo, out, gpu_left, gpu_right = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for line in (repo / "traces/real-4gpu.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["model"] in GPU1_MODELS:
            row["ttft_slo_s"] = TTFT_SLO_S
            rows.append(row)
    if len(rows) != 583:
        sys.exit(f"GPU 1 的請求應該是 583 個，現在是 {len(rows)} 個")
    (out / "trace.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    base = yaml.safe_load((repo / "experiments/main-oversub/models.yaml").read_text(encoding="utf-8"))
    models = [m for m in base["models"] if m["name"] in GPU1_MODELS]
    if [m["name"] for m in models] != ["large-1", "small-1", "large-2", "small-2"]:
        sys.exit(f"main-oversub 的 GPU 1 模型跟預期不同：{[m['name'] for m in models]}")
    for side, gpu in (("naive", gpu_left), ("heat", gpu_right)):
        cfg = {k: v for k, v in base.items() if k != "models"}
        cfg["models"] = [dict(m, gpu=gpu) for m in models]
        (out / f"models-{side}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                                 encoding="utf-8")
    print(f"流量 {len(rows)} 個請求、兩邊模型設定已寫到 {out}")


if __name__ == "__main__":
    main()
