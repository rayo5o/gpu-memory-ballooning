"""python -m scheduler：在筆電印出兩個演算法的決策範例。"""

import json
from dataclasses import asdict

from . import GPU, Model, Request, place_models, schedule_requests


def main() -> None:
    gib = 1024 ** 3
    placement = place_models([
        Model("small", gib, 100, 65536, 0.05),
        Model("large", 3 * gib, 400, 131072, 0.05),
    ], [GPU(0, 32 * gib, 2 * gib), GPU(1, 32 * gib, 2 * gib)])
    requests = [Request("long", "large", 0, 600, 100, 6),
                Request("short1", "small", 0, 200, 100, 6),
                Request("short2", "small", 0, 200, 100, 6)]
    print(json.dumps({"placement": asdict(placement),
                      "requests": asdict(schedule_requests(requests, now_s=0))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
