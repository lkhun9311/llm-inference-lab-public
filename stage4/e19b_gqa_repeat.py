"""E19b: SmolLM2 fp32 decode at batch 64 took ~4x batch 32 in E19 (4.0x and 4.2x in two runs). Hypothesis: kvcache.py repeats the 3 KV
heads to 9 with repeat_interleave every step, copying K and V (64 x 9 x 257 x 64 x 4 B = 38 MB each, per layer, 30
layers) — GQA saves cache memory but this re-materialises full multi-head K/V on every decode step.
Test: the same decode step with attention computed two ways, on the same cache:
  repeat   K/V repeated to 9 heads (what kvcache.py does)
  grouped  q reshaped to (B, 3 kv heads, 3 queries per kv head, D) and multiplied against the 3 cached heads
           directly — no copy of K/V. Note: this also changes the matmul shape (3 query rows per kv head), so the
           speedup belongs to the implementation, not to copying alone (stage 4 milestone review).
Both must give numerically close logits (fp32 max |diff| ~3e-5 recorded; bf16 identical); timed at batch 1, 16, 32, 64 (fp32 and bf16), context 256, median of 7, the two
measured interleaved with the first alternating per rep.
Run: MEM=8G run stage4/e19b_gqa_repeat.py > results/e19b_gqa_repeat.json
"""
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage3"))
from kvcache import KVCache, forward_cached  # noqa: E402
from models import Llama, apply_rope, rope_cos_sin  # noqa: E402

torch.manual_seed(0)
CTX, REPS = 256, 7


@torch.inference_mode()
def decode_step(m, idx, cache, grouped):
    """One decode token for every row of idx (B, 1) at position cache.len; same math as kvcache.forward_cached."""
    B = idx.size(0)
    start, end = cache.len, cache.len + 1
    x = m.embed_tokens(idx)
    hd = m.cfg["hidden_size"] // m.cfg["num_attention_heads"]
    cos, sin = rope_cos_sin(end, hd, m.cfg["rope_theta"], idx.device)
    cos, sin = cos[start:end], sin[start:end]
    for l, blk in enumerate(m.layers):
        h = blk.input_layernorm(x)
        q = blk.q_proj(h).view(B, 1, blk.n_head, blk.hd).transpose(1, 2)
        k = blk.k_proj(h).view(B, 1, blk.n_kv, blk.hd).transpose(1, 2)
        v = blk.v_proj(h).view(B, 1, blk.n_kv, blk.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        cache.write(l, start, k, v)
        K, V = cache.read(l, end)                                     # (B, n_kv, end, D)
        rep = blk.n_head // blk.n_kv
        if grouped:
            # decode has one query position, so each kv head's `rep` query heads become `rep` rows of one matmul:
            # (B, n_kv, rep, D) @ (B, n_kv, D, end). No broadcasting, so K/V are read in place, never expanded.
            # (A first version used K.unsqueeze(2) — a broadcast matmul, which expands K internally; the profiler
            # showed copy_ still dominating, so that version did not test the hypothesis.)
            qg = q.reshape(B, blk.n_kv, rep, blk.hd)
            s = qg @ K.transpose(-2, -1) / math.sqrt(blk.hd)                       # (B, n_kv, rep, end)
            y = (s.softmax(-1, dtype=torch.float32).to(V.dtype) @ V).view(B, blk.n_head, 1, blk.hd)
        else:
            K, V = K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1)
            s = q @ K.transpose(-2, -1) / math.sqrt(blk.hd)
            y = s.softmax(-1, dtype=torch.float32).to(V.dtype) @ V
        x = x + blk.o_proj(y.transpose(1, 2).reshape(B, 1, -1))
        h = blk.post_attention_layernorm(x)
        x = x + blk.down_proj(F.silu(blk.gate_proj(h)) * blk.up_proj(h))
    x = m.norm(x)
    w = m.embed_tokens.weight if m.lm_head is None else m.lm_head.weight
    cache.len = end
    return x @ w.T


out = {"experiment": "E19b GQA repeat vs grouped decode", "torch": torch.__version__, "context": CTX,
       "loadavg_at_start": open("/proc/loadavg").read().split()[:3]}
for dt in (torch.float32, torch.bfloat16):
    m = Llama.from_hf(dtype=dt)
    res = {}
    for B in (1, 16, 32, 64):
        ids = torch.randint(0, 1000, (B, CTX + 1))
        cache = KVCache.for_model(m, B, CTX + 1, dt)
        with torch.inference_mode():
            forward_cached(m, ids[:, :CTX], cache)
        row = {}
        logits = {}
        def step(grouped):
            cache.len = CTX
            return decode_step(m, ids[:, CTX:], cache, grouped)
        for grouped in (False, True):
            logits[grouped] = step(grouped).float()                   # warm-up + the logits to compare
        ts = {False: [], True: []}
        for rep in range(REPS):                                       # interleaved, the first alternating per rep
            for grouped in ((False, True) if rep % 2 == 0 else (True, False)):
                t = time.perf_counter(); step(grouped); ts[grouped].append((time.perf_counter() - t) * 1e3)
        row["repeat_ms"] = round(statistics.median(ts[False]), 3)
        row["grouped_ms"] = round(statistics.median(ts[True]), 3)
        row["max_abs_logit_diff"] = (logits[True] - logits[False]).abs().max().item()
        # size of the two repeated K/V tensors materialised per step across layers (allocation volume, not measured
        # memory traffic — stage 4 review)
        row["repeat_output_bytes_materialized"] = 2 * m.cfg["num_hidden_layers"] * B * m.cfg["num_attention_heads"] \
            * (CTX + 1) * (m.cfg["hidden_size"] // m.cfg["num_attention_heads"]) * (torch.finfo(dt).bits // 8)
        res[B] = row
        del cache
    out[str(dt).removeprefix("torch.")] = res
    del m
print(json.dumps(out, indent=1))
