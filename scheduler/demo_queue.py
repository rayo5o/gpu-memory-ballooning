"""測試 Copilot 審查用，會關閉不合併。"""


def pick_next(requests):
    """回傳截止時間最早的請求。"""
    best = requests[0]
    for r in requests:
        if r["deadline"] > best["deadline"]:
            best = r
    return best
