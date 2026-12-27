"""E17b: in E17, bf16 GPT-2's cached decode logits drifted up to 15.2 from a full recompute. Where does that start?

GPT-2 bf16, prompt 1, the 64-token cached greedy sequence of E17.
A  per decode step: max |cached logits - full-recompute logits|, and whether top-1 agrees (how the drift grows)
B  per layer: K in the cache built one token at a time (decode) vs K from one prefill of the whole sequence —
   max |diff|, first differing position, number of differing positions
C  a single linear layer: one row alone vs the same row inside a 20-row matmul, fp32 and bf16 (is the matmul itself
   row-count dependent?)
Run: MEM=4G run stage4/e17b_bf16_drift.py > results/e17b_bf16_drift.json
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage3"))
from kvcache import KVCache, forward_cached, generate_cached  # noqa: E402
from models import GPT2, snapshot  # noqa: E402
from generate import PROMPTS  # noqa: E402

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(snapshot("openai-community/gpt2"))
m = GPT2.from_hf(dtype=torch.bfloat16)
ids = tok(PROMPTS[0], return_tensors="pt").input_ids
T = ids.size(1)
seq = generate_cached(m, ids, 64)
L = seq.size(1)
out = {"experiment": "E17b bf16 cache drift", "prompt_tokens": T, "sequence_tokens": L}

steps = []
with torch.inference_mode():
    c = KVCache.for_model(m, 1, L, torch.bfloat16)
    forward_cached(m, seq[:, :T], c)
    for j in range(T, L - 1):
        a = forward_cached(m, seq[:, j:j + 1], c)[0, -1].float()
        b = m(seq[:, :j + 1], last_only=True)[0, -1].float()
        steps.append({"length": j + 1, "max_abs": (a - b).abs().max().item(), "top1_same": bool(a.argmax() == b.argmax())})
out["A_per_step"] = steps

layers = []
with torch.inference_mode():
    step = KVCache.for_model(m, 1, L, torch.bfloat16)
    forward_cached(m, seq[:, :T], step)
    for j in range(T, L):
        forward_cached(m, seq[:, j:j + 1], step)
    once = KVCache.for_model(m, 1, L, torch.bfloat16)
    forward_cached(m, seq, once)
for l in range(m.cfg["n_layer"]):
    dk = (step.k[l, 0] - once.k[l, 0]).float().abs()
    per_pos = dk.amax(dim=(0, 2))
    nz = (per_pos > 0).nonzero()
    layers.append({"layer": l, "k_max_abs": dk.max().item(),
                   "first_differing_position": int(nz[0]) if len(nz) else None,
                   "positions_differing": int((per_pos > 0).sum())})
out["B_per_layer_k"] = layers

res = {}
for dt in (torch.float32, torch.bfloat16):
    mm = GPT2.from_hf(dtype=dt)
    x = torch.randn(20, 768).to(dt)
    with torch.inference_mode():
        one, many = mm.h[0].c_attn(x[-1:]), mm.h[0].c_attn(x)[-1:]
    res[str(dt).removeprefix("torch.")] = {"max_abs": (one.float() - many.float()).abs().max().item(),
                                           "elements_differ": int((one != many).sum()), "elements": one.numel()}
    del mm
out["C_row_alone_vs_in_20_rows_c_attn"] = res
print(json.dumps(out, indent=1))
