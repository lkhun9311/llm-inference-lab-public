"""E16b: E16 A's first multinomial TV landed in the top 5% of the noise-only TVs (10 of 200 larger).
Chance or bias? Same setup as E16 A (GPT-2 fp32, prompt 1, top-k 50, 200k draws), 20 seeds,
next to 200 noise-only TVs.
Seed 1 is the draw E16 A made then: one bulk torch.multinomial call from a fresh generator.
E16 A now draws from one shared generator (chunked helper, then bulk), so its current TVs (0.00366, 0.00391)
are not this file's seed 1, and seed_1_rank_among_20 describes the original draw (code review, issue #7).
Run: .venvs/lab/bin/python stage3/e16b_multinomial_seeds.py > results/e16b_multinomial_seeds.json
"""
import json, statistics, sys
import torch
from transformers import AutoTokenizer
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import GPT2, snapshot
from generate import PROMPTS
import sampling as S

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(snapshot("openai-community/gpt2"))
m = GPT2.from_hf()
with torch.inference_mode():
    logits = m(tok(PROMPTS[1], return_tensors="pt").input_ids, last_only=True)[:, -1]
probs = S.top_k_threshold(logits, 50).softmax(-1)
sup = (probs[0] > 0).nonzero().flatten()
p = probs[0, sup].double()
N = 200_000


def tv(counts):
    return 0.5 * (counts.double() / counts.sum() - p).abs().sum().item()


mn = {s: tv(torch.bincount(torch.multinomial(probs[0], N, replacement=True,
                                              generator=torch.Generator().manual_seed(s)),
                           minlength=probs.size(1))[sup]) for s in range(20)}
noise = sorted(tv(torch.distributions.Multinomial(N, p).sample()) for _ in range(200))
nmed = statistics.median(noise)
print(json.dumps({"experiment": "E16b multinomial TV over seeds", "draws": N, "seeds": 20,
                  "multinomial_tv_by_seed": mn, "multinomial_median": statistics.median(mn.values()),
                  "seed_1_rank_among_20": sorted(mn.values(), reverse=True).index(mn[1]) + 1,
                  "noise_repeats": len(noise), "noise_median": nmed, "noise_p95": noise[190],
                  "share_of_seeds_above_noise_median": sum(v > nmed for v in mn.values()) / len(mn)}, indent=1))
