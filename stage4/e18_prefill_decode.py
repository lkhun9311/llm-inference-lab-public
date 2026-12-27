"""E18: what a KV cache buys — prefill vs decode, cached vs recomputed, and what it costs in memory.

GPT-2 (124M) and SmolLM2-135M (Llama, GQA 9 query / 3 KV heads), fp32 and bf16, batch 1, CPU:
  A  prefill: one forward over a prompt of T tokens (fills the cache) — ms at T = 16, 64, 256, 1000
  B  one next-token step at context L = 16, 64, 256, 1000:
       decode  1 new token attending over L cached positions
       nocache stage 3's step: a forward over all L tokens, last-position logits only
     measured interleaved, the one going first alternating per rep; median of 7
  C  generation: 16-token prompt + 240 new greedy tokens, cached vs no-cache, total seconds (median of 3 rounds,
     order alternating); same tokens?
  D  cache size: formula 2 x layers x kv_heads x head_dim x tokens x bytes vs the allocated tensors, per token and at
     1,024 tokens
Run: MEM=8G run stage4/e18_prefill_decode.py > results/e18_prefill_decode.json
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
from kvcache import KVCache, cache_bytes_formula, forward_cached, generate_cached  # noqa: E402
from models import GPT2, Llama  # noqa: E402
from generate import greedy  # noqa: E402

torch.manual_seed(0)
LENS = [16, 64, 256, 1000]   # GPT-2 has 1,024 learned positions; a step at L needs position L+1
REPS = 7
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
out = {"experiment": "E18 prefill vs decode", "torch": torch.__version__, "threads": torch.get_num_threads(),
       "cpu": cpu, "loadavg_at_start": open("/proc/loadavg").read().split()[:3], "lengths": LENS, "reps": REPS,
       "note": "shared desktop (gpuaas kind cluster running), capped run, cpu.weight 20 + nice 10; compare ratios"}


def ms(f):
    t = time.perf_counter(); f(); return (time.perf_counter() - t) * 1e3


@torch.inference_mode()
def measure(m, dt):
    r = {"prefill_ms": {}, "step_ms": {}}
    for T in LENS:
        ids = torch.randint(0, 1000, (1, T))
        cache = KVCache.for_model(m, 1, T, dt)
        def pre():
            cache.len = 0; forward_cached(m, ids, cache)
        pre()
        r["prefill_ms"][T] = round(statistics.median(ms(pre) for _ in range(REPS)), 3)
    for L in LENS:
        ids = torch.randint(0, 1000, (1, L + 1))
        cache = KVCache.for_model(m, 1, L + 1, dt)
        cache.len = 0; forward_cached(m, ids[:, :L], cache)              # context of L tokens in the cache
        def dec():
            cache.len = L; forward_cached(m, ids[:, L:], cache)
        def nocache():
            m(ids[:, :L + 1], last_only=True)
        dec(); nocache()
        d, n = [], []
        for rep in range(REPS):
            for which in ((dec, d), (nocache, n)) if rep % 2 == 0 else ((nocache, n), (dec, d)):
                which[1].append(ms(which[0]))
        r["step_ms"][L] = {"decode": round(statistics.median(d), 3), "nocache": round(statistics.median(n), 3),
                           "nocache_over_decode": round(statistics.median(n) / statistics.median(d), 2)}
    ids = torch.randint(0, 1000, (1, 16))
    # 3 rounds, the order alternating per round; medians (stage 4 review: one fixed-order run was weak evidence)
    tcs, tns = [], []
    for rnd in range(3):
        for which in (("c", "n") if rnd % 2 == 0 else ("n", "c")):
            t = time.perf_counter()
            if which == "c":
                a = generate_cached(m, ids, 240); tcs.append(time.perf_counter() - t)
            else:
                b = greedy(m, ids, 240); tns.append(time.perf_counter() - t)
    tc, tn = statistics.median(tcs), statistics.median(tns)
    r["generate_240"] = {"cached_s": round(tc, 3), "nocache_s": round(tn, 3), "speedup": round(tn / tc, 2),
                         "cached_s_all": [round(x, 3) for x in tcs], "nocache_s_all": [round(x, 3) for x in tns],
                         "same_tokens": bool(torch.equal(a, b)),
                         "first_diff": None if torch.equal(a, b) else int((a[0] != b[0]).nonzero()[0]) - 16}
    nbytes = torch.finfo(dt).bits // 8
    c = KVCache.for_model(m, 1, 1024, dt)
    r["cache"] = {"formula_bytes_per_token": cache_bytes_formula(m, 1, 1, nbytes),
                  "formula_bytes_1024": cache_bytes_formula(m, 1, 1024, nbytes),
                  "allocated_bytes_1024": c.nbytes(),
                  "weights_bytes": sum(p.numel() * p.element_size() for p in m.parameters())}
    return r


for name, cls in [("gpt2", GPT2), ("smollm2_135m_llama", Llama)]:
    for dt in (torch.float32, torch.bfloat16):
        m = cls.from_hf(dtype=dt)
        out[f"{name}_{str(dt).removeprefix('torch.')}"] = measure(m, dt)
        del m
print(json.dumps(out, indent=1))
