"""E14b: why did bf16 GPT-2 greedy output diverge from transformers.generate at token 14?

Hypothesis A: transformers.generate uses a KV cache, my loop recomputes the whole sequence,
and in bf16 the two orders round differently. Hypothesis B: the implementations differ
(e.g. HF Conv1D addmm on an (in, out) weight vs my Linear on the transposed copy).
Compare four greedy runs per prompt: mine (no cache), HF use_cache=False, HF use_cache=True,
and mine in fp32. At each pair's first mismatch, record the top-2 logits of the next token
under mine bf16, HF bf16 and mine fp32, all on the shared prefix with a full forward.
Indices in the *_vs_* fields count from the start of the sequence (prompt included).
Limit: every top-2 is a full, uncached forward on the shared prefix. For an HF cache vs no-cache
split this shows the two runs chose differently and how close the uncached top-2 was; it does not
record the cached step's own logits, so it does not say which cached operation rounded differently.
Run: .venvs/lab/bin/python stage3/e14b_bf16_divergence.py > results/e14b_bf16_divergence.json
"""
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import GPT2, snapshot
from generate import PROMPTS, greedy
NEW = 32

repo = "openai-community/gpt2"
tok = AutoTokenizer.from_pretrained(snapshot(repo))
mine = GPT2.from_hf(repo, dtype=torch.bfloat16)
mine32 = GPT2.from_hf(repo, dtype=torch.float32)
ref = AutoModelForCausalLM.from_pretrained(snapshot(repo), dtype=torch.bfloat16, attn_implementation="eager").eval()


def first_mismatch(x, y):
    """First index where the two sequences differ. A sequence that ends early (HF stops at EOS,
    my loop does not) differs at the shorter length; None only if both are identical."""
    n = min(x.size(1), y.size(1))
    d = (x[0, :n] != y[0, :n]).nonzero()
    if len(d):
        return d[0].item()
    return None if x.size(1) == y.size(1) else n


@torch.inference_mode()
def top2_gap(model, ids):
    lg = model(ids)
    lg = lg.logits if hasattr(lg, "logits") else lg
    v, i = lg[0, -1].float().topk(2)
    return {"top2_ids": i.tolist(), "top2_logits": v.tolist(), "gap": (v[0] - v[1]).item()}


out = {"experiment": "E14b bf16 greedy divergence", "per_prompt": []}
for p in PROMPTS:
    ids = tok(p, return_tensors="pt").input_ids
    L = ids.size(1)
    with torch.inference_mode():
        hf_nocache = ref.generate(ids, max_new_tokens=NEW, do_sample=False, use_cache=False, pad_token_id=50256)
        hf_cache = ref.generate(ids, max_new_tokens=NEW, do_sample=False, use_cache=True, pad_token_id=50256)
    m16, m32 = greedy(mine, ids, NEW), greedy(mine32, ids, NEW)
    r = {"prompt": p,
         "mine_bf16_vs_hf_nocache_bf16": first_mismatch(m16, hf_nocache),
         "mine_bf16_vs_hf_cache_bf16": first_mismatch(m16, hf_cache),
         "hf_nocache_vs_hf_cache_bf16": first_mismatch(hf_nocache, hf_cache),
         "mine_fp32_vs_hf_cache_bf16": first_mismatch(m32, hf_cache),
         "mine_fp32_vs_mine_bf16": first_mismatch(m32, m16)}
    runs = {"mine_bf16": m16, "hf_nocache_bf16": hf_nocache, "hf_cache_bf16": hf_cache, "mine_fp32": m32}
    r["lengths"] = {k: v.size(1) for k, v in runs.items()}   # unequal = one run stopped (EOS) early
    r["splits"] = []
    for a, b in [("mine_bf16", "hf_nocache_bf16"), ("hf_nocache_bf16", "hf_cache_bf16"), ("mine_fp32", "mine_bf16")]:
        j = first_mismatch(runs[a], runs[b])
        if j is None:
            continue
        if j >= min(runs[a].size(1), runs[b].size(1)):     # same tokens, different stopping point
            r["splits"].append({"pair": f"{a} vs {b}", "termination_differs_at": j - L})
            continue
        prefix = runs[a][:, :j]                # both runs agree on every token before j
        r["splits"].append({
            "pair": f"{a} vs {b}", "new_token_index": j - L,
            "chosen": {a: tok.decode(runs[a][0, j]), b: tok.decode(runs[b][0, j])},
            "top2_mine_bf16_full": top2_gap(mine, prefix),
            "top2_hf_bf16_full": top2_gap(ref, prefix),
            "top2_mine_fp32_full": top2_gap(mine32, prefix)})
    out["per_prompt"].append(r)


# How often is the next-token top-2 an exact tie in bf16? GPT-2 logits sit near -100 (bf16 step 0.5),
# SmolLM2 logits near +-25 (step 0.125). Positions: every position of the fp32 greedy sequences.
from models import Llama
ties = {}
for name, cls, rid in [("gpt2", GPT2, repo), ("smollm2_135m_llama", Llama, "HuggingFaceTB/SmolLM2-135M")]:
    t = AutoTokenizer.from_pretrained(snapshot(rid))
    m16_, m32_ = cls.from_hf(rid, dtype=torch.bfloat16), cls.from_hf(rid, dtype=torch.float32)
    n = zero = flip = 0
    top_abs = []
    for p in PROMPTS:
        seq = greedy(m32_, t(p, return_tensors="pt").input_ids, NEW)
        with torch.inference_mode():
            l16 = m16_(seq)[0].float()
            l32 = m32_(seq)[0]
        v16, _ = l16.topk(2, dim=-1)
        n += seq.size(1)
        zero += (v16[:, 0] == v16[:, 1]).sum().item()
        flip += (l32.argmax(-1) != l16.argmax(-1)).sum().item()
        top_abs.append(v16[:, 0].abs())
    ta = torch.cat(top_abs)
    ties[name] = {"positions": n, "bf16_top2_exact_tie": zero, "bf16_vs_fp32_argmax_differs": flip,
                  "median_abs_top_logit": ta.median().item()}
out["bf16_top2_ties"] = ties
print(json.dumps(out, indent=1, ensure_ascii=False))
