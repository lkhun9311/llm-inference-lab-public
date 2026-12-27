"""E16: sampling, checked against its definition on real GPT-2 logits.

A  Are both samplers (multinomial, exponential race) consistent with the target distribution?
   Total-variation distance of 200k draws vs the exact probabilities, placed in the distribution
   of TV that pure sampling noise gives (exact multinomial counts of the same size, 200 repeats).
   One run per sampler: this checks consistency, it is not a goodness-of-fit test.
B  Temperature: entropy, top-1 probability and the top-p(0.9) set size per temperature.
C  top-k with ties: threshold rule keeps all ties, exact rule keeps k.
D  top-p written two ways (descending "mass before < p" vs vLLM-style ascending
   "mass from the bottom <= 1 - p"): number of rows whose masks differ, over 1,000 real
   logit rows x 5 values of p.
E  Cost per call on vocab 50,257 at batch 1 and 64 (median of 50).
F  Seeds and batching: request A sampled alone, then batched with request B placed after it
   ([A, B]) and before it ([B, A]). With one shared generator, A's noise is the slice of one
   stream at A's row, so it depends on A's position; with a generator per request it does not.
Run: .venvs/lab/bin/python stage3/e16_sampling.py > results/e16_sampling.json
"""
import json, math, statistics, sys, time
import torch
from transformers import AutoTokenizer
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import GPT2, snapshot
from generate import PROMPTS, greedy
import sampling as S

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(snapshot("openai-community/gpt2"))
model = GPT2.from_hf(dtype=torch.float32)
out = {"experiment": "E16 sampling", "torch": torch.__version__}

with torch.inference_mode():
    ids = tok(PROMPTS[1], return_tensors="pt").input_ids
    logits = model(ids, last_only=True)[:, -1]                 # (1, 50257)

# A ------------------------------------------------------------------
N, K = 200_000, 50
probs = S.top_k_threshold(logits, K).softmax(-1)
support = (probs[0] > 0).nonzero().flatten()
p = probs[0, support].double()
g = torch.Generator().manual_seed(1)
# An (N, vocab) tensor would be 200,000 x 50,257 x 4 B = 37.4 GiB (the 2026-11-14 OOM).
# multinomial draws N times from one row; the exponential race runs CHUNK rows at a time (~0.2 GiB x 3).
CHUNK = 1_000
# "multinomial" and "exponential" test the helpers as E and generation call them (one draw per row,
# rows chunked). "multinomial_bulk" is torch.multinomial drawing N from one row: a different kernel
# path (no exponential noise), kept as a separate label.
rows_of = lambda n: probs.expand(n, -1).contiguous()
draws = {
    "multinomial": torch.cat([S.sample_multinomial(rows_of(min(CHUNK, N - i)), generator=g).flatten()
                              for i in range(0, N, CHUNK)]),
    "exponential": torch.cat([S.sample_exponential(rows_of(min(CHUNK, N - i)), generator=g).flatten()
                              for i in range(0, N, CHUNK)]),
    "multinomial_bulk": torch.multinomial(probs[0], N, replacement=True, generator=g),
}
def tv(counts):
    return 0.5 * (counts.double() / counts.sum() - p).abs().sum().item()
res = {"draws": N, "top_k": K, "support": len(support)}
for name, d in draws.items():
    c = torch.bincount(d, minlength=probs.size(1))[support]
    res[name] = {"tv_vs_exact": tv(c), "outside_support": int((probs[0, d] == 0).sum())}
noise = sorted(tv(torch.distributions.Multinomial(N, p).sample()) for _ in range(200))
res["tv_pure_sampling_noise"] = {"repeats": len(noise), "median": statistics.median(noise),
                                 "p95": noise[int(0.95 * len(noise))], "max": noise[-1]}
for name in draws:   # where each sampler's TV falls among the noise-only TVs
    res[name]["noise_runs_with_larger_tv"] = sum(n > res[name]["tv_vs_exact"] for n in noise)
out["A_distribution"] = res

# B ------------------------------------------------------------------
res = {}
for t in (0.3, 0.7, 1.0, 1.5):
    pr = S.apply_temperature(logits, t).softmax(-1)[0]
    ent = -(pr[pr > 0] * pr[pr > 0].log()).sum().item()
    kept = (S.top_p_desc(S.apply_temperature(logits, t), 0.9) > float("-inf")).sum().item()
    res[t] = {"entropy_nats": round(ent, 3), "top1_prob": round(pr.max().item(), 4),
              "top_p_0.9_set_size": kept}
res["top1_token"] = tok.decode(logits.argmax())
out["B_temperature"] = res

# C ------------------------------------------------------------------
tied = torch.tensor([[5.0, 4.0, 3.0, 3.0, 3.0, 1.0]])
out["C_topk_ties"] = {"logits": tied.tolist()[0], "k": 3,
                      "threshold_kept": int((S.top_k_threshold(tied, 3) > float("-inf")).sum()),
                      "exact_kept": int((S.top_k_exact(tied, 3) > float("-inf")).sum())}
# how often does real GPT-2 output have a tie at the k-th value? (fp32 and bf16, k=50, 1,000 rows)
with torch.inference_mode():
    seqs = [greedy(model, tok(pp, return_tensors="pt").input_ids, 330) for pp in PROMPTS]
    rows = torch.cat([model(s)[0] for s in seqs])[:1000]          # every position's logits
model16 = GPT2.from_hf(dtype=torch.bfloat16)
with torch.inference_mode():
    rows16 = torch.cat([model16(s)[0] for s in seqs])[:1000].float()
def ties_at_k(r, k=50):
    kth = r.topk(k, -1).values[:, -1:]
    return int(((r == kth).sum(-1) > 1).sum())
def kept_more_than_k(r, k=50):     # what the threshold rule actually keeps beyond k
    kept = (S.top_k_threshold(r, k) > float("-inf")).sum(-1)
    return {"rows": int((kept > k).sum()), "max_kept": int(kept.max()), "median_kept": int(kept.median())}
out["C_topk_ties"]["real_rows"] = rows.size(0)
out["C_topk_ties"]["rows_with_tie_at_k50_fp32"] = ties_at_k(rows)
out["C_topk_ties"]["rows_with_tie_at_k50_bf16"] = ties_at_k(rows16)
out["C_topk_ties"]["threshold_keeps_more_than_50_fp32"] = kept_more_than_k(rows)
out["C_topk_ties"]["threshold_keeps_more_than_50_bf16"] = kept_more_than_k(rows16)

# D ------------------------------------------------------------------
res = {}
for pv in (0.5, 0.8, 0.9, 0.95, 0.99):
    a = S.top_p_desc(rows, pv) > float("-inf")
    b = S.top_p_asc(rows, pv) > float("-inf")
    diff = (a != b).any(-1)
    res[pv] = {"rows_differ": int(diff.sum()), "median_kept": int(a.sum(-1).median()),
               "max_extra_tokens": int((a.sum(-1) - b.sum(-1)).abs().max())}
out["D_top_p_two_ways"] = res

# E ------------------------------------------------------------------
def cost(fn, x, n=50):
    fn(x); ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(x); ts.append((time.perf_counter() - t) * 1e6)
    return round(statistics.median(ts), 1)
res = {}
for B in (1, 64):
    x = rows[:B].contiguous() if B <= rows.size(0) else None
    pr = x.softmax(-1)
    res[B] = {
        "softmax_us": cost(lambda v: v.softmax(-1), x),
        "top_k50_threshold_us": cost(lambda v: S.top_k_threshold(v, 50), x),
        "top_p0.9_sort_us": cost(lambda v: S.top_p_asc(v, 0.9), x),
        "multinomial_us": cost(lambda v: S.sample_multinomial(v), pr),
        "exponential_us": cost(lambda v: S.sample_exponential(v), pr),
        "greedy_argmax_us": cost(lambda v: v.argmax(-1), x),
    }
out["E_cost_us"] = res

# F ------------------------------------------------------------------
pa = rows[0:1].softmax(-1); pb = rows[500:501].softmax(-1)
def shared(batch, seed=7):
    g = torch.Generator().manual_seed(seed)
    return S.sample_exponential(batch, generator=g)[:, 0].tolist()
def per_request(batch, seeds):
    q = torch.empty_like(batch)
    for i, s in enumerate(seeds):
        q[i].exponential_(generator=torch.Generator().manual_seed(s))
    return S.sample_exponential(batch, q=q)[:, 0].tolist()
trials = 200
changed = {"shared_A_then_B": 0, "shared_B_then_A": 0, "per_request_A_then_B": 0, "per_request_B_then_A": 0}
for s in range(trials):
    alone = shared(pa, s)[0]
    changed["shared_A_then_B"] += shared(torch.cat([pa, pb]), s)[0] != alone
    changed["shared_B_then_A"] += shared(torch.cat([pb, pa]), s)[1] != alone
    alone = per_request(pa, [s])[0]
    changed["per_request_A_then_B"] += per_request(torch.cat([pa, pb]), [s, 999])[0] != alone
    changed["per_request_B_then_A"] += per_request(torch.cat([pb, pa]), [999, s])[1] != alone
out["F_seed_and_batch"] = {"trials": trials, "request_A_token_changed": changed}
print(json.dumps(out, indent=1, ensure_ascii=False))
