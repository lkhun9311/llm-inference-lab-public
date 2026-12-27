"""E33: on the real model, does speculative sampling draw tokens the way the target does? (a sanity check;
the exact proof is tests/test_specdec.py)

SmolLM2-135M fp32, temperature 1, k = 2, a fixed repetitive prompt so n-gram lookup has something to propose.
Each run emits 3 tokens from a fresh seed, so the first step can use both drafts; the first two are compared.
For the first token, and for the second token given the most common first token, the empirical distribution is compared with the target's p by total variation distance (TV).
Sampling noise alone gives a nonzero TV, so the same number of tokens is drawn directly from p, many times over,
and the speculative TV is reported next to that spread.
Proposers: self-draft from 15 of 30 layers sampling at the same temperature (q a real distribution), and n-gram
lookup (q a point mass).
Run: MEM=4G run stage19/e33_sampling_distribution.py > results/e33_sampling_distribution.json
"""
import json
import os
import sys
from collections import Counter

import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from specdec import DraftProposer, NgramProposer, TruncatedLlama, speculative_generate  # noqa: E402
from kvcache import KVCache, forward_cached  # noqa: E402
from models import Llama, snapshot, revision  # noqa: E402

torch.set_num_threads(4)
REPO = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "for i in range(10):\n    print(i)\nfor i in range(10):\n    print(i)\nfor j in range(10):\n"
RUNS = 4000
K = 2
TEMP = 1.0
BASELINE_REPEATS = 200

tok = AutoTokenizer.from_pretrained(snapshot(REPO))
m = Llama.from_hf(REPO, dtype=torch.float32)
ids = tok(PROMPT, return_tensors="pt").input_ids
T = ids.size(1)


@torch.inference_mode()
def target_probs(seq):
    cache = KVCache.for_model(m, 1, seq.size(1), torch.float32)
    return (forward_cached(m, seq, cache)[0, -1].float() / TEMP).softmax(-1).double()


def tv(counts, p, n):
    emp = torch.zeros_like(p)
    for t, c in counts.items():
        emp[t] = c / n
    return 0.5 * (emp - p).abs().sum().item()


def baseline(p, n, seed):
    """TVs of n direct draws from p, repeated: the spread sampling noise alone produces."""
    g = torch.Generator().manual_seed(seed)
    tvs = []
    for _ in range(BASELINE_REPEATS):
        draws = torch.multinomial(p.float(), n, replacement=True, generator=g).tolist()
        tvs.append(tv(Counter(draws), p, n))
    tvs.sort()
    return {"median": tvs[len(tvs) // 2], "p95": tvs[int(0.95 * len(tvs))], "max": tvs[-1]}


p1 = target_probs(ids)
out = {"experiment": "E33 speculative sampling keeps the target distribution (sanity check)",
       "torch": torch.__version__, "revision": revision(REPO), "prompt": PROMPT, "runs": RUNS, "k": K,
       "temperature": TEMP, "baseline_repeats": BASELINE_REPEATS, "proposers": {}}
for pname in ("self_draft_15", "ngram"):
    first, pairs, st_all = Counter(), Counter(), Counter()
    for seed in range(RUNS):
        g = torch.Generator().manual_seed(seed)
        if pname == "ngram":
            prop = NgramProposer()
        else:
            prop = DraftProposer(TruncatedLlama(m, 15), T + 3 + 2 * K + 2, temperature=TEMP, generator=g)
        st = {}
        seq = speculative_generate(m, ids, 3, prop, K, temperature=TEMP, generator=g, stats=st)[0, T:T + 2].tolist()
        first[seq[0]] += 1
        pairs[tuple(seq)] += 1
        st_all.update({key: v for key, v in st.items() if key != "verify_len"})
    x1, n1 = first.most_common(1)[0]
    second = Counter({b: c for (a, b), c in pairs.items() if a == x1})
    p2 = target_probs(torch.cat([ids, torch.tensor([[x1]])], dim=1))
    out["proposers"][pname] = {
        "stats": dict(st_all),
        "first_token": {"tv": tv(first, p1, RUNS), "noise": baseline(p1, RUNS, 1),
                        "top": [[tok.decode([t]), c / RUNS, p1[t].item()] for t, c in first.most_common(5)]},
        "second_token_given_most_common_first": {
            "first": tok.decode([x1]), "n": n1, "tv": tv(second, p2, n1), "noise": baseline(p2, n1, 2),
            "top": [[tok.decode([t]), c / n1, p2[t].item()] for t, c in second.most_common(5)]},
    }
    print(pname, json.dumps(out["proposers"][pname]["first_token"]["tv"]), file=sys.stderr, flush=True)

print(json.dumps(out, indent=1))
