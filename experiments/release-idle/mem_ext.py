"""vLLM worker 擴充：在模型程式裡加兩個可以從外面呼叫的函式。

vllm serve 加上 --worker-extension-cls mem_ext.MemExt，並設 VLLM_SERVER_DEV_MODE=1，就能用
  curl -X POST localhost:<port>/collective_rpc -d '{"method": "mem_stats"}'
呼叫。回傳 {"results": [每個 worker 的回傳值]}，單卡只有一個。

mem_stats：PyTorch 自己記的用量。reserved 是快取配置器從顯示卡借來、留在手上的總量；
           allocated 是其中真的有張量在用的部分。兩者的差就是「借了沒在用、但也不還」的空間。
release：  叫 PyTorch 把留著沒在用的空間還給顯示卡（torch.cuda.empty_cache），模型照樣繼續服務。
kvcached 的 KV cache 是直接向 CUDA 要的記憶體，不經過 PyTorch 快取配置器，不受 release 影響。
"""
import gc
import time

import torch

MIB = 1024 * 1024


def _stats() -> dict:
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / MIB, 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / MIB, 1),
        "max_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 1),
        "device_used_mib": round((total - free) / MIB, 1),
    }


class MemExt:
    def mem_stats(self) -> dict:
        return _stats()

    def release(self) -> dict:
        before = _stats()
        t = time.perf_counter()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        ms = (time.perf_counter() - t) * 1000
        return {"before": before, "after": _stats(), "release_ms": round(ms, 1)}
