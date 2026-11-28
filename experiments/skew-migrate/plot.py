#!/usr/bin/env python3
"""把 skew-migrate（#176）和 #146 的平均放置並排畫，圖和 combined.csv 存在第一個結果資料夾。

  attainment.png  左：平均放置（#146，oversub-migrate 的 naive、paper、migrate_lo），右：集中放置（本實驗）。
                  橫軸播放速度，縱軸 2 秒內回應的比例，點是 3 輪平均，直線段是最低到最高
  hot_models.png  集中放置時最熱的 large-0、large-1（都從卡 0 開始，搬卡組的備份在冷卡 2、3）各自 2 秒內回應的比例，
                  比較論文排程和論文排程加搬卡：large-1 搬去冷卡後若變好，差距會出現在這裡
用法：python experiments/skew-migrate/plot.py <本實驗結果資料夾> <#146 的結果資料夾> <#140 的結果資料夾>
平均放置那邊照 oversub-migrate/plot.py 的規則合併（同一輪出現在多份時用前面那份，所以 #146 放在 #140 前面）。
"""
import csv
import importlib.util
import logging
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize import EXTRA, FIELDS, details, summarize  # noqa: E402

_spec = importlib.util.spec_from_file_location("migrate_plot", HERE.parent / "oversub-migrate" / "plot.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

SPEEDS = _base.SPEEDS
INK, MUTED = _base.INK, _base.MUTED
# 跟 oversub-migrate/plot.py 同色：搬卡組兩邊都用 migrate_lo 的顏色（門檻都是 0.003）
_base.MODES["migrate"] = ("論文排程 + 搬卡（門檻 0.003）",) + _base.MODES["migrate_lo"][1:]
EVEN_MODES = ("naive", "paper", "migrate_lo")
SKEW_MODES = ("naive", "paper", "migrate")
HOT = ("large-0", "large-1")


def main() -> None:
    skew_dir, even_dirs = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    skew = [dict(r, placement="skew", source=skew_dir.name) for r in summarize(skew_dir)]
    even = [dict(r, placement="even") for r in _base.combine(even_dirs) if r["mode"] in EVEN_MODES]
    with open(skew_dir / "combined.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["placement"] + FIELDS + EXTRA + ["source"], lineterminator="\n")
        w.writeheader()
        w.writerows(even + skew)
    runs = defaultdict(set)
    for r in even + skew:
        runs[(r["placement"], r["mode"])].add(int(r["round"]))
    print("用到的輪次：" + "；".join(f"{p} {m} {sorted(v)}" for (p, m), v in sorted(runs.items())))

    plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "sans-serif"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    _base.draw(left, even, "ttft_slo_attainment", 100, EVEN_MODES)
    _base.draw(right, skew, "ttft_slo_attainment", 100, SKEW_MODES)
    left.set_ylabel("2 秒內回應第一個字的比例（%）", color=INK)
    left.set_title("平均放置（#146）：每張卡一樣擠", loc="left", fontsize=11, color=INK)
    right.set_title("集中放置（#176）：熱門 7B 集中在卡 0、1", loc="left", fontsize=11, color=INK)
    right.legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("4 張 RTX 5090、16 個模型：搬卡在兩種初始放置下的效果（點是 3 輪平均，直線段是最低到最高）",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(skew_dir / "attainment.png", dpi=150)

    _, per_model = details(skew_dir, summarize(skew_dir))
    fig, axes = plt.subplots(1, len(HOT), figsize=(12, 4.8), sharey=True)
    for ax, model in zip(axes, HOT):
        rows = [r for r in per_model if r["model"] == model and r["ttft_slo_attainment"] is not None]
        _base.draw(ax, rows, "ttft_slo_attainment", 100, ("paper", "migrate"))
        ax.set_title(f"{model}（集中放置，從卡 0 開始）", loc="left", fontsize=11, color=INK)
    axes[0].set_ylabel("這個模型 2 秒內回應的比例（%）", color=INK)
    axes[-1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(skew_dir / "hot_models.png", dpi=150)
    print(f"寫出 {skew_dir / 'combined.csv'}、attainment.png、hot_models.png")


if __name__ == "__main__":
    main()
