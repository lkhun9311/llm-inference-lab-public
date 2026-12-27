"""E19: why engines batch decode — tokens per second vs batch size at a fixed context.

Each request has 256 tokens of context in the cache; one decode step then produces one token for every request in
the batch. B = 1, 2, 4, 8, 16, 32, 64. Step time (median of 7) and tokens/s = B / step. GPT-2 and SmolLM2-135M,
fp32 and bf16, CPU. Also: weights bytes / step time at B = 1 — a hypothetical one-pass rate: what reading every weight exactly once per
step would take; actual traffic can be lower (cache residency) or higher (packing, reloads) — not a measurement
of memory traffic (stage 4 review).
Run: MEM=8G run stage4/e19_batch_decode.py > results/e19_batch_decode.json
"""
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage3"))
from kvcache import KVCache, forward_cached  # noqa: E402
from models import GPT2, Llama  # noqa: E402

torch.manual_seed(0)
CTX, BATCHES, REPS = 256, [1, 2, 4, 8, 16, 32, 64], 7
out = {"experiment": "E19 batch decode", "torch": torch.__version__, "threads": torch.get_num_threads(),
       "context": CTX, "batches": BATCHES, "reps": REPS, "loadavg_at_start": open("/proc/loadavg").read().split()[:3],
       "note": "shared desktop, capped run, cpu.weight 20 + nice 10; compare ratios"}


@torch.inference_mode()
def run(m, dt):
    r = {"weights_bytes": sum(p.numel() * p.element_size() for p in m.parameters()), "by_batch": {}}
    for B in BATCHES:
        ids = torch.randint(0, 1000, (B, CTX + 1))
        cache = KVCache.for_model(m, B, CTX + 1, dt)
        forward_cached(m, ids[:, :CTX], cache)                           # 256 tokens of context per request
        def step():
            cache.len = CTX; forward_cached(m, ids[:, CTX:], cache)
        step()
        ts = []
        for _ in range(REPS):
            t = time.perf_counter(); step(); ts.append((time.perf_counter() - t) * 1e3)
        med = statistics.median(ts)
        r["by_batch"][B] = {"step_ms": round(med, 3), "tokens_per_s": round(B / med * 1e3, 1),
                            "cache_bytes": cache.nbytes()}
        del cache
    b1 = r["by_batch"][1]["step_ms"]
    r["one_pass_weight_rate_gb_s_b1"] = round(r["weights_bytes"] / (b1 / 1e3) / 1e9, 1)
    r["throughput_b64_over_b1"] = round(r["by_batch"][64]["tokens_per_s"] / r["by_batch"][1]["tokens_per_s"], 1)
    return r


for name, cls in [("gpt2", GPT2), ("smollm2_135m_llama", Llama)]:
    for dt in (torch.float32, torch.bfloat16):
        m = cls.from_hf(dtype=dt)
        out[f"{name}_{str(dt).removeprefix('torch.')}"] = run(m, dt)
        del m
print(json.dumps(out, indent=1))
