"""E17: does generation with a KV cache give the same answers as recomputing everything?

For GPT-2 and SmolLM2-135M (Llama), fp32 and bf16, 3 prompts, 64 new greedy tokens:
  - token sequences: cached vs stage 3's no-cache loop vs transformers generate(use_cache=True)
  - prefill logits (every prompt position) vs a full forward over the prompt
  - every decode step: the cached last-token logits vs a full forward over the same prefix (max |diff|, argmax agree)
A cache changes which matmuls run (one row against the cache instead of the whole sequence), so fp32 logits may
differ in the last bits; the question is whether any decision changes.
Run: MEM=8G run stage4/e17_kvcache_correctness.py > results/e17_kvcache_correctness.json
"""
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage3"))
from kvcache import KVCache, forward_cached, generate_cached  # noqa: E402
from models import GPT2, Llama, snapshot  # noqa: E402
from generate import PROMPTS, greedy  # noqa: E402

NEW = 64
out = {"experiment": "E17 KV cache correctness", "torch": torch.__version__, "new_tokens": NEW, "prompts": PROMPTS}

for name, cls, repo in [("gpt2", GPT2, "openai-community/gpt2"), ("smollm2_135m_llama", Llama, "HuggingFaceTB/SmolLM2-135M")]:
    tok = AutoTokenizer.from_pretrained(snapshot(repo))
    res = {}
    for dt in (torch.float32, torch.bfloat16):
        m = cls.from_hf(repo, dtype=dt)
        ref = AutoModelForCausalLM.from_pretrained(snapshot(repo), dtype=dt, attn_implementation="eager").eval()
        rows = []
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids
            T = ids.size(1)
            cached = generate_cached(m, ids, NEW)
            nocache = greedy(m, ids, NEW)
            with torch.inference_mode():
                hf = ref.generate(ids, max_new_tokens=NEW, do_sample=False, use_cache=True,
                                  pad_token_id=tok.eos_token_id)
            def first_diff(a, b):
                """first differing NEW token within the common length; a different stopping point (HF stops at EOS,
                the local loops always emit NEW tokens) is reported separately as hf_new_tokens (stage 4 review)."""
                n = min(a.size(1), b.size(1))
                d = (a[0, :n] != b[0, :n]).nonzero()
                return d[0].item() - T if len(d) else None
            # prefill logits over every prompt position
            cache = KVCache.for_model(m, 1, T + NEW, dt)
            with torch.inference_mode():
                pre = forward_cached(m, ids, cache, last_only=False).float()
                full = m(ids).float()
            # each decode step along the cached sequence vs a full forward over the same prefix
            step_max, step_agree = 0.0, 0
            cache = KVCache.for_model(m, 1, T + NEW, dt)
            with torch.inference_mode():
                forward_cached(m, cached[:, :T], cache)
                for j in range(T, cached.size(1) - 1):
                    a = forward_cached(m, cached[:, j:j + 1], cache)[0, -1].float()
                    b = m(cached[:, :j + 1], last_only=True)[0, -1].float()
                    step_max = max(step_max, (a - b).abs().max().item())
                    step_agree += int(a.argmax() == b.argmax())
            rows.append({
                "prompt_tokens": T,
                "cached_vs_nocache_first_diff": first_diff(cached, nocache),
                "cached_vs_hf_cache_first_diff": first_diff(cached, hf),
                "hf_new_tokens": hf.size(1) - T,                                   # < NEW: HF stopped at EOS
                "prefill_vs_full_max_abs": (pre - full).abs().max().item(),
                "decode_steps": cached.size(1) - 1 - T,
                "decode_vs_full_max_abs": step_max,
                "decode_argmax_agree": step_agree,
                "text_cached": tok.decode(cached[0, T:]),
            })
        res[str(dt).removeprefix("torch.")] = rows
        del m, ref
    out[name] = res
print(json.dumps(out, indent=1, ensure_ascii=False))
