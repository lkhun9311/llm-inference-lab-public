"""E16c: E16 D found the two top-p formulations (descending "mass before < p" and vLLM's
ascending "mass from the bottom <= 1 - p") disagree on up to 215 of 1,000 rows at p = 0.99.
In exact arithmetic they are the same rule. Hypothesis: fp32 rounding in the cumulative sum
(50,257 terms summed from opposite ends). Test: the same rows in fp32 and in fp64.
Rows: the same 1,000 real GPT-2 fp32 logit rows as E16 C/D.
Run: .venvs/lab/bin/python stage3/e16c_top_p_fp64.py > results/e16c_top_p_fp64.json
"""
import json, sys
import torch
from transformers import AutoTokenizer
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import GPT2, snapshot
from generate import PROMPTS, greedy
import sampling as S

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(snapshot("openai-community/gpt2"))
model = GPT2.from_hf(dtype=torch.float32)
with torch.inference_mode():
    seqs = [greedy(model, tok(pp, return_tensors="pt").input_ids, 330) for pp in PROMPTS]
    rows = torch.cat([model(s)[0] for s in seqs])[:1000]
out = {"experiment": "E16c top-p descending vs ascending, fp32 vs fp64", "rows": rows.size(0)}
for name, r in (("float32", rows), ("float64", rows.double())):
    res = {}
    for pv in (0.5, 0.8, 0.9, 0.95, 0.99):
        a = S.top_p_desc(r, pv) > float("-inf")
        b = S.top_p_asc(r, pv) > float("-inf")
        res[pv] = {"rows_differ": int((a != b).any(-1).sum()),
                   "max_extra_tokens": int((a.sum(-1) - b.sum(-1)).abs().max())}
    out[name] = res
print(json.dumps(out, indent=1))
