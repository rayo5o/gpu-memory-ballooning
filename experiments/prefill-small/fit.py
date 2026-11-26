#!/usr/bin/env python3
"""從 prefill.csv 算每個模型的 prefill 速度（#170）。

prefill.py 的量法：時間 = 固定開銷 + 輸入長度 / prefill 速度。這裡對每個模型取第 1 輪以後（第 0 輪是暖機）
的所有量測，算「時間對輸入長度」的最小平方迴歸直線，速度 = 1 / 斜率（每秒幾個 token），
另外印出固定開銷（截距）和 R²（直線解釋了多少變化，越接近 1 越像直線）。

用法：python3 experiments/prefill-small/fit.py <結果資料夾>/prefill.csv
"""
import csv
import sys
from collections import defaultdict


def fit(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """回傳（斜率、截距、R²）。"""
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    syy = sum((y - my) ** 2 for _, y in points)
    slope = sxy / sxx
    return slope, my - slope * mx, (sxy * sxy / (sxx * syy) if syy else 1.0)


def main() -> None:
    by_model = defaultdict(list)
    with open(sys.argv[1], newline="") as f:
        for r in csv.DictReader(f):
            if r["run"] != "0":
                by_model[r["model"]].append((float(r["prompt_tokens"]), float(r["seconds"])))
    print("model,points,tokens_per_s,overhead_ms,r2")
    for model, points in by_model.items():
        slope, intercept, r2 = fit(points)
        print(f"{model},{len(points)},{1 / slope:.0f},{intercept * 1000:.1f},{r2:.4f}")


if __name__ == "__main__":
    main()
