"""E34: does speculative decoding make SmolLM2-135M decode faster on this CPU, and does the cost model explain why?

fp32, 4 threads, the E32 prompts, 128 new tokens.
  1. forward cost: the target's cached forward of t = 1..9 new tokens at context ~T+64, and one self-draft token
     (8 and 15 of 30 layers); median of repeated timings
  2. end to end: plain cached greedy vs speculative greedy (n-gram, self-draft 8 and 15) for k = 1, 2, 4, 8,
     and plain cached sampling vs speculative sampling (self-draft 15, k = 4) at temperature 1; reps interleaved
  3. prediction: tokens per step x cost(1) / (draft cost per step + verify cost of the step's tokens), from the
     measured costs, next to the paper's form (1 - a^(k+1)) / ((1 - a)(c k + 1)), which assumes verifying k+1
     tokens costs one target step
Run: MEM=6G run stage19/e34_speedup.py > results/e34_speedup.json
"""
import json
import os
import statistics
import sys
import time

import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from specdec import DraftProposer, NgramProposer, TruncatedLlama, speculative_generate  # noqa: E402
from kvcache import KVCache, forward_cached, generate_cached  # noqa: E402
from models import Llama, snapshot, revision  # noqa: E402
from generate import PROMPTS  # noqa: E402

torch.set_num_threads(4)
REPO = "HuggingFaceTB/SmolLM2-135M"
NEW = 128
KS = (1, 2, 4, 8)
REPS = 3
REPETITIVE = "for i in range(10):\n    print(i)\nfor i in range(10):\n    print(i)\nfor j in range(10):\n"
prompts = PROMPTS + [REPETITIVE]

tok = AutoTokenizer.from_pretrained(snapshot(REPO))
m = Llama.from_hf(REPO, dtype=torch.float32)
out = {"experiment": "E34 speculative decoding speed on CPU", "torch": torch.__version__, "revision": revision(REPO),
       "threads": torch.get_num_threads(), "new_tokens": NEW, "reps": REPS, "loadavg_start": os.getloadavg()}


def median_time(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


# 1. forward costs at a decode-like context
@torch.inference_mode()
def forward_cost(model, ctx, t):
    cache = KVCache.for_model(model, 1, ctx + 16, torch.float32)
    forward_cached(model, torch.randint(0, 1000, (1, ctx)), cache)
    x = torch.randint(0, 1000, (1, t))

    def step():
        cache.len = ctx                                  # the same positions every time
        forward_cached(model, x, cache, last_only=False)
    step()
    return median_time(step, 30)


CTX = 96
cost = {"context": CTX, "target_ms": {t: 1e3 * forward_cost(m, CTX, t) for t in range(1, 10)},
        "draft_ms": {L: 1e3 * forward_cost(TruncatedLlama(m, L), CTX, 1) for L in (8, 15)}}
out["forward_cost"] = cost
print("costs", cost, file=sys.stderr, flush=True)


# 2. end to end
@torch.inference_mode()
def plain_sample(ids, n, g):
    cache = KVCache.for_model(m, 1, ids.size(1) + n, torch.float32)
    logits = forward_cached(m, ids, cache)
    seq = ids[0].tolist()
    for i in range(n):
        nxt = int(torch.multinomial(logits[0, -1].float().softmax(-1), 1, generator=g))
        seq.append(nxt)
        if i < n - 1:
            logits = forward_cached(m, torch.tensor([[nxt]]), cache)
    return seq


def configs(T):
    yield "plain_greedy", None, lambda ids: generate_cached(m, ids, NEW), None
    for k in KS:
        yield "ngram", k, None, lambda: NgramProposer()
        for L in (8, 15):
            yield f"self_draft_{L}", k, None, lambda L=L, k=k: DraftProposer(TruncatedLlama(m, L), T + NEW + 2 * k + 2)


runs = []
for pi, p in enumerate(prompts):
    ids = tok(p, return_tensors="pt").input_ids
    T = ids.size(1)
    times = {}
    for rep in range(REPS):                              # interleave so drift in machine load hits every config
        for name, k, plain, make in configs(T):
            st = {}
            t0 = time.perf_counter()
            if plain:
                plain(ids)
            else:
                speculative_generate(m, ids, NEW, make(), k, stats=st)
            times.setdefault((name, k), []).append(time.perf_counter() - t0)
            if st:
                times[(name, k, "stats")] = st
        g1, g2 = torch.Generator().manual_seed(rep), torch.Generator().manual_seed(rep)
        t0 = time.perf_counter()
        plain_sample(ids, NEW, g1)
        times.setdefault(("plain_sample", None), []).append(time.perf_counter() - t0)
        st = {}
        t0 = time.perf_counter()
        speculative_generate(m, ids, NEW, DraftProposer(TruncatedLlama(m, 15), T + NEW + 10, temperature=1.0,
                                                        generator=g2), 4, temperature=1.0, generator=g2, stats=st)
        times.setdefault(("spec_sample_self_draft_15", 4), []).append(time.perf_counter() - t0)
        times.setdefault(("spec_sample_self_draft_15", 4, "stats_reps"), []).append(st)
    for key, v in times.items():
        if len(key) == 2:
            row = {"prompt": pi, "config": key[0], "k": key[1], "median_s": statistics.median(v), "all_s": v,
                   "tokens_per_s": NEW / statistics.median(v)}
            if (key[0], key[1], "stats") in times:
                row["stats"] = times[(key[0], key[1], "stats")]
            if (key[0], key[1], "stats_reps") in times:
                row["stats_reps"] = times[(key[0], key[1], "stats_reps")]
            runs.append(row)
    print("prompt", pi, "done", file=sys.stderr, flush=True)


# 3. prediction from the measured costs
def predict(row):
    st = row.get("stats")
    if not st or not st["steps"]:
        return None
    steps = st["steps"]
    per_step_tokens = NEW / steps                         # what the run actually emitted per target forward
    drafted = st["proposed"] / steps
    c1 = cost["target_ms"][1]
    # The mean verify cost over the steps actually taken, each weighted by its own token count (milestone review).
    verify = sum(cost["target_ms"][t] * c for t, c in st["verify_len"].items()) / steps
    draft = 0.0 if row["config"] == "ngram" else drafted * cost["draft_ms"][int(row["config"].rsplit("_", 1)[1])]
    pred = {"tokens_per_step": per_step_tokens, "speedup_measured_costs": per_step_tokens * c1 / (draft + verify)}
    if row["config"] != "ngram" and st["tested"]:
        # The paper's form assumes every draft is accepted independently with one probability a.
        # a is estimated from the drafts actually compared, not from all proposed ones: drafts after the first
        # rejection in a step are never tested (milestone review).
        a, k = st["accepted"] / st["tested"], row["k"]
        c = cost["draft_ms"][int(row["config"].rsplit("_", 1)[1])] / c1
        pred["alpha"] = a
        pred["speedup_paper_form"] = (1 - a ** (k + 1)) / ((1 - a) * (c * k + 1)) if a < 1 else (k + 1) / (c * k + 1)
    return pred


base = {r["prompt"]: r["median_s"] for r in runs if r["config"] == "plain_greedy"}
base_s = {r["prompt"]: r["median_s"] for r in runs if r["config"] == "plain_sample"}
for r in runs:
    ref = base_s if "sample" in r["config"] else base
    r["speedup"] = ref[r["prompt"]] / r["median_s"]
    r["predicted"] = predict(r)
out["runs"] = runs
out["loadavg_end"] = os.getloadavg()
print(json.dumps(out, indent=1))
