"""E32: does greedy speculative decoding emit exactly what plain cached greedy emits?

GPT-2 (n-gram lookup) and SmolLM2-135M (n-gram lookup and self-drafts from its first 8 and 15 of 30 layers), fp32,
the stage 3 prompts plus one repetitive prompt, 128 new tokens, k = 1, 2, 4, 8.
The target sees drafts in a multi-token forward instead of one token at a time, so its logits may differ from the
plain path in the last bits; the question is whether any emitted token changes.
On a mismatch the plain path's top-2 logit margin at that position is recorded.
Acceptance counts come along: they are E34's acceptance rates (timing is E34's).
Run: MEM=6G run stage19/e32_greedy_equivalence.py > results/e32_greedy_equivalence.json
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from specdec import DraftProposer, NgramProposer, TruncatedLlama, speculative_generate  # noqa: E402
from kvcache import KVCache, forward_cached, generate_cached  # noqa: E402
from models import GPT2, Llama, snapshot, revision  # noqa: E402
from generate import PROMPTS  # noqa: E402

torch.set_num_threads(4)
NEW = 128
KS = (1, 2, 4, 8)
REPETITIVE = "for i in range(10):\n    print(i)\nfor i in range(10):\n    print(i)\nfor j in range(10):\n"
prompts = PROMPTS + [REPETITIVE]
out = {"experiment": "E32 greedy speculative decoding equals plain cached greedy", "torch": torch.__version__,
       "threads": torch.get_num_threads(), "new_tokens": NEW, "ks": list(KS), "prompts": prompts, "models": {}}


@torch.inference_mode()
def margin_at(model, seq, T, pos):
    """Plain path's top-2 logit gap for the token at absolute position pos of seq, computed the way
    generate_cached computed it: prefill the T prompt tokens, then one token per forward (milestone review)."""
    cache = KVCache.for_model(model, 1, seq.size(1), torch.float32)
    logits = forward_cached(model, seq[:, :T], cache)
    for j in range(T, pos):
        logits = forward_cached(model, seq[:, j:j + 1], cache)
    top = logits[0, -1].topk(2).values
    return (top[0] - top[1]).item()


for name, cls, repo, drafts in [("gpt2", GPT2, "openai-community/gpt2", []),
                                ("smollm2_135m", Llama, "HuggingFaceTB/SmolLM2-135M", [8, 15])]:
    tok = AutoTokenizer.from_pretrained(snapshot(repo))
    m = cls.from_hf(repo, dtype=torch.float32)
    res = {"revision": revision(repo), "runs": []}
    for pi, p in enumerate(prompts):
        ids = tok(p, return_tensors="pt").input_ids
        T = ids.size(1)
        plain = generate_cached(m, ids, NEW)
        for k in KS:
            props = {"ngram": NgramProposer()}
            for L in drafts:
                props[f"self_draft_{L}"] = DraftProposer(TruncatedLlama(m, L), T + NEW + 2 * k + 2)
            for pname, prop in props.items():
                st = {}
                spec = speculative_generate(m, ids, NEW, prop, k, stats=st)
                diff = (spec[0] != plain[0]).nonzero()
                row = {"prompt": pi, "k": k, "proposer": pname, "equal": len(diff) == 0, **st}
                if len(diff):
                    pos = diff[0].item()
                    row.update(first_diff=pos - T, plain_top2_margin=margin_at(m, plain, T, pos))
                res["runs"].append(row)
                print(name, pi, k, pname, row["equal"], st, file=sys.stderr, flush=True)
    res["all_equal"] = all(r["equal"] for r in res["runs"])
    out["models"][name] = res

print(json.dumps(out, indent=1))
