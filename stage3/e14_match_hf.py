"""E14: do the from-scratch GPT-2 and Llama produce the same logits as Hugging Face transformers?

For each model, in fp32 and bf16: run both implementations on the same prompts and compare
- max |logit difference| over every position and vocab entry,
- next-token argmax agreement over every position,
- greedy continuation of 32 tokens (my loop vs transformers.generate, do_sample=False).
Also checks the hand-written causal attention against F.scaled_dot_product_attention.
Run: .venvs/lab/bin/python stage3/e14_match_hf.py > results/e14_match_hf.json
"""
import json, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import transformers
from models import GPT2, Llama, causal_attention, n_params, revision, snapshot
from generate import PROMPTS, greedy

torch.manual_seed(0)
NEW = 32


out = {"experiment": "E14 from-scratch vs transformers", "torch": torch.__version__,
       "transformers": transformers.__version__,
       "revisions": {r: revision(r) for r in ("openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M")},
       "scope": "one unpadded prompt per call (no attention mask), batch 1, CPU",
       "prompts": PROMPTS, "new_tokens": NEW}

q, k, v = torch.randn(3, 1, 4, 37, 64).unbind(0)
out["attention_vs_sdpa_max_abs"] = (causal_attention(q, k, v)
                                    - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max().item()

for name, cls, repo in [("gpt2", GPT2, "openai-community/gpt2"), ("smollm2_135m_llama", Llama, "HuggingFaceTB/SmolLM2-135M")]:
    tok = AutoTokenizer.from_pretrained(snapshot(repo))
    res = {}
    for dt in (torch.float32, torch.bfloat16):
        t0 = time.perf_counter()
        mine = cls.from_hf(repo, dtype=dt)
        t_mine = time.perf_counter() - t0
        ref = AutoModelForCausalLM.from_pretrained(snapshot(repo), dtype=dt, attn_implementation="eager").eval()
        r = {"params_mine": n_params(mine), "params_hf": sum(p.numel() for p in ref.parameters()),
             "load_seconds_mine": round(t_mine, 2), "per_prompt": []}
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids
            with torch.inference_mode():
                a = mine(ids).float(); b = ref(ids).logits.float()
                g_ref = ref.generate(ids, max_new_tokens=NEW, do_sample=False, num_beams=1,
                                     pad_token_id=tok.eos_token_id)
            g_mine = greedy(mine, ids, NEW)
            n_ref = g_ref.size(1) - ids.size(1)
            same = (g_mine[0, ids.size(1):ids.size(1) + n_ref] == g_ref[0, ids.size(1):]).tolist()
            r["per_prompt"].append({
                "prompt_tokens": ids.size(1),
                "max_abs_logit_diff": (a - b).abs().max().item(),
                "logit_scale_max_abs": b.abs().max().item(),
                "argmax_agree": f"{(a.argmax(-1) == b.argmax(-1)).sum().item()}/{ids.size(1)}",
                "greedy_tokens_compared": n_ref,
                "greedy_first_mismatch": same.index(False) if False in same else None,
                "greedy_text_mine": tok.decode(g_mine[0, ids.size(1):]),
            })
        res[str(dt).removeprefix("torch.")] = r
        del mine, ref
    out[name] = res
print(json.dumps(out, indent=1, ensure_ascii=False))
