"""E20: three ways to lay out a KV cache — and why PagedAttention uses blocks.

A  Same answers: GPT-2 fp32, prompt 2, 128 new greedy tokens with the contiguous, growing and paged (block 16)
   caches; tokens and per-step logits compared with the contiguous cache.
B  Cost per decode step at context L = 64, 256, 512 (GPT-2 fp32, batch 1, median of 15): contiguous preallocated vs
   growing (torch.cat each step) vs paged (gather the block table each step). On CPU the paged read is a gather copy;
   a GPU paged-attention kernel reads blocks in place, so B shows the bookkeeping, not a kernel.
C  Memory reserved for a batch of requests that finish at different lengths (seeded uniform lengths 32..1024, 64
   requests, GPT-2 fp32 73,728 B/token): contiguous reserves max_len = 1024 per request up front; paged reserves
   ceil(len / 16) blocks. Pure accounting from the measured per-token size; the length distribution is synthetic.
Run: MEM=8G run stage4/e20_cache_layouts.py > results/e20_cache_layouts.json
"""
import json
import math
import os
import random
import statistics
import sys
import time

import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage3"))
from kvcache import GrowingCache, KVCache, PagedCache, cache_bytes_formula, forward_cached  # noqa: E402
from models import GPT2, snapshot  # noqa: E402
from generate import PROMPTS  # noqa: E402

torch.manual_seed(0)
BLOCK = 16
m = GPT2.from_hf(dtype=torch.float32)
c = m.cfg
L_, H, D = c["n_layer"], c["n_head"], c["n_embd"] // c["n_head"]
out = {"experiment": "E20 KV cache layouts", "torch": torch.__version__, "block": BLOCK}


def caches(max_len):
    return {"contiguous": KVCache(L_, 1, H, D, max_len, torch.float32),
            "growing": GrowingCache(L_, torch.float32),
            "paged": PagedCache(L_, H, D, math.ceil(max_len / BLOCK), BLOCK, torch.float32)}


# A ---------------------------------------------------------------------------------------------------------------
tok = AutoTokenizer.from_pretrained(snapshot("openai-community/gpt2"))
ids = tok(PROMPTS[1], return_tensors="pt").input_ids
NEW = 128
seqs, steps = {}, {}
with torch.inference_mode():
    for name, cache in caches(ids.size(1) + NEW).items():
        logits = forward_cached(m, ids, cache)
        seq, rows = [ids], [logits[0, -1]]
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        for _ in range(NEW - 1):
            seq.append(nxt)
            logits = forward_cached(m, nxt, cache)
            rows.append(logits[0, -1])
            nxt = logits[:, -1].argmax(-1, keepdim=True)
        seq.append(nxt)
        seqs[name], steps[name] = torch.cat(seq, 1), torch.stack(rows)
out["A_same_answers"] = {
    name: {"same_tokens_as_contiguous": bool(torch.equal(seqs[name], seqs["contiguous"])),
           "max_abs_logit_diff_vs_contiguous": (steps[name] - steps["contiguous"]).abs().max().item()}
    for name in ("growing", "paged")}

# B ---------------------------------------------------------------------------------------------------------------
res = {}
with torch.inference_mode():
    for Lc in (64, 256, 512):
        x = torch.randint(0, 1000, (1, Lc + 1))
        row = {}
        for name, cache in caches(Lc + 1).items():
            forward_cached(m, x[:, :Lc], cache)
            def step():
                # the same reset for every layout: rewind the length and write position Lc again. Every layout's
                # write() honours its start position (growing truncates then appends; paged reuses the block it
                # already owns), so nothing layout-specific runs inside the timed region (stage 4 review, minor 4).
                cache.len = Lc
                forward_cached(m, x[:, Lc:], cache)
            step()
            ts = []
            for _ in range(15):
                t = time.perf_counter(); step(); ts.append((time.perf_counter() - t) * 1e3)
            row[name] = round(statistics.median(ts), 3)
        res[Lc] = row
out["B_decode_step_ms"] = res

# C ---------------------------------------------------------------------------------------------------------------
rng = random.Random(0)
lengths = [rng.randint(32, 1024) for _ in range(64)]
per_tok = cache_bytes_formula(m, 1, 1, 4)
used = sum(lengths) * per_tok
contig = 64 * 1024 * per_tok
paged = sum(math.ceil(n / BLOCK) * BLOCK for n in lengths) * per_tok
out["C_memory_for_64_requests"] = {
    "bytes_per_token": per_tok, "lengths_min_median_max": [min(lengths), int(statistics.median(lengths)), max(lengths)],
    "used_bytes": used,
    "contiguous_reserved_bytes": contig, "contiguous_waste_pct": round(100 * (contig - used) / contig, 1),
    "paged_reserved_bytes": paged, "paged_waste_pct": round(100 * (paged - used) / paged, 2),
    "paged_waste_bound_per_request_tokens": BLOCK - 1}
print(json.dumps(out, indent=1))
