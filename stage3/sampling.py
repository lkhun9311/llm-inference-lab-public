"""Sampling from next-token logits, written from the definitions.

logits (B, V) -> temperature -> top-k -> top-p -> probabilities -> one token per row.
Masked entries become -inf so softmax gives them probability 0.
"""
import torch


def apply_temperature(logits, t):
    """t < 1 sharpens, t > 1 flattens. t = 0 is not defined here (division by zero);
    engines special-case it as greedy argmax."""
    if not t > 0:
        raise ValueError(f"temperature must be > 0, got {t}")
    return logits / t


def top_k_threshold(logits, k):
    """Keep every logit >= the k-th largest. Ties at the k-th value all survive
    (vLLM apply_top_k_top_p_pytorch does the same: logits_sort < kth is masked)."""
    if not 1 <= k <= logits.size(-1):
        raise ValueError(f"k must be in 1..{logits.size(-1)}, got {k}")
    kth = logits.topk(k, dim=-1).values[:, -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_k_exact(logits, k):
    """Keep exactly k entries (torch.topk picks among ties)."""
    idx = logits.topk(k, dim=-1).indices
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, idx, logits.gather(-1, idx))


def top_p_desc(logits, p):
    """Smallest set of top tokens whose probability sum reaches p (nucleus).
    Sort descending; keep a token if the mass *before* it is still < p.
    Probabilities and sums are taken in fp32 (fp64 for fp64 input): in bf16 the running sum
    stalls and the kept mass falls short of p (milestone review, 2026-11-14). The mass before
    a token is the cumulative sum shifted by one, not cumsum - probs, which can round up to
    p early. p = 1 keeps everything; the top token is always kept."""
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    if p == 1:
        return logits.clone()
    work = torch.float64 if logits.dtype == torch.float64 else torch.float32
    s, idx = logits.sort(dim=-1, descending=True)
    probs = s.to(work).softmax(-1)
    before = torch.cat([torch.zeros_like(probs[:, :1]), probs.cumsum(-1)[:, :-1]], dim=-1)
    drop = before >= p
    drop[:, 0] = False
    s = s.masked_fill(drop, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, idx, s)


def top_p_asc(logits, p):
    """The same rule written from the bottom, as vLLM's apply_top_k_top_p_pytorch does:
    sort ascending, drop tokens while the cumulative mass from the bottom is <= 1 - p,
    and always keep the largest. Same steps as vllm/v1/sample/ops/topk_topp_sampler.py:242-262
    (vLLM 4b88a438fb). Sums in fp32 (fp64 for fp64 input), as top_p_desc. p = 1 keeps
    everything (otherwise a probability that underflows to 0 has cum <= 0 and is dropped)."""
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    if p == 1:
        return logits.clone()
    work = torch.float64 if logits.dtype == torch.float64 else torch.float32
    s, idx = logits.sort(dim=-1, descending=False)
    cum = s.to(work).softmax(-1).cumsum(-1)
    drop = cum <= 1 - p
    drop[:, -1] = False
    s = s.masked_fill(drop, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, idx, s)


def sample_multinomial(probs, generator=None):
    return torch.multinomial(probs, 1, generator=generator)


def sample_exponential(probs, q=None, generator=None):
    """argmax(p_i / E_i) with E_i ~ Exp(1) picks i with probability p_i
    (the smallest of independent E_i / p_i ~ Exp(p_i) wins with probability p_i / sum p)."""
    if q is None:
        q = torch.empty_like(probs).exponential_(generator=generator)
    return (probs / q).argmax(-1, keepdim=True)
