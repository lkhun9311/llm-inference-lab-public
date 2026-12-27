"""Speculative decoding on the stage 3 models and the stage 4 KV cache, batch 1.

One step:
  1. a proposer guesses up to k next tokens d_1..d_k (cheaply: n-gram lookup or a shallow draft)
  2. the target runs once on [pending, d_1..d_k] and gives k+1 next-token distributions P_0..P_k,
     where P_i is the target's distribution after d_1..d_i
  3. the drafts are accepted left to right; at the first rejection a replacement token is drawn and the step ends;
     if all k are accepted, a bonus token is drawn from P_k
So a step emits between 1 and k+1 tokens for one target forward.

The KV cache holds every emitted token except the last one ("pending"), which is the next forward's first input.
After a step, the cache keeps pending and the accepted drafts; entries for the rejected token and its suffix are
discarded by moving cache.len back (the next write overwrites them).

Acceptance (Leviathan et al. 2023, section 2.3; Chen et al. 2023):
  greedy    accept d_i while it equals argmax P_{i-1}; the replacement is argmax P_{i-1}
  sampling  accept d_i with probability min(1, p(d_i) / q(d_i)), where q is the distribution that actually produced
            d_i (a point mass for n-gram lookup and an argmax draft); on rejection draw from max(0, p - q)
            normalised. Each emitted token is then distributed exactly as the target's p.
"""
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage4"))
from kvcache import KVCache, forward_cached  # noqa: E402


# ---------------------------------------------------------------- acceptance rules (pure, tested without models)

def accept_greedy(draft, P):
    """draft: list of k token ids; P: (k+1, V) target logits or probabilities.
    Returns (m, token): m drafts accepted, then token = argmax of P_m (the replacement, or the bonus if m == k)."""
    best = P.argmax(-1).tolist()
    m = 0
    while m < len(draft) and draft[m] == best[m]:
        m += 1
    return m, best[m]


def accept_prob(p, q, d):
    """Probability of accepting draft token d. p: target probabilities (V,); q: draft probabilities (V,), or None
    for a point mass on d (then q(d) = 1)."""
    qd = 1.0 if q is None else q[d].item()
    return min(1.0, p[d].item() / qd)


def residual(p, q, d):
    """The distribution to draw from after rejecting d: max(0, p - q) normalised (q None: a point mass on d)."""
    if q is None:
        r = p.clone()
        r[d] = 0
    else:
        r = (p - q).clamp_min(0)
    s = r.sum()
    if not s > 0:
        # only reachable when p == q, where rejection has probability 0
        raise ValueError("rejected a draft whose target and draft distributions agree")
    return r / s


def accept_sampled(draft, P, Q, u):
    """draft: list of k token ids; P: (k+1, V) target probabilities; Q: list of k draft distributions (V,) or None
    for point masses; u: k uniforms in [0, 1).
    Returns (m, dist): m drafts accepted, and the distribution the step's last token is drawn from
    (the residual at the first rejection, or P_k as the bonus if all k are accepted).
    The randomness is passed in so that tests can enumerate every branch exactly."""
    for i, d in enumerate(draft):
        q = None if Q is None else Q[i]
        if not u[i] < accept_prob(P[i], q, d):
            return i, residual(P[i], q, d)
    return len(draft), P[len(draft)]


# ---------------------------------------------------------------- proposers

class NgramProposer:
    """Prompt lookup: find the most recent earlier occurrence of the context's last n tokens (longest n first,
    n_max down to n_min) and propose the up to k tokens that followed it. No model; q is a point mass.
    The same idea as vLLM's `ngram` method; the matching details here are this file's own."""

    def __init__(self, n_min=1, n_max=3):
        self.n_min, self.n_max = n_min, n_max

    def propose(self, ctx, k):
        L = len(ctx)
        for n in range(min(self.n_max, L - 1), self.n_min - 1, -1):
            tail = ctx[L - n:]
            for s in range(L - n - 1, -1, -1):          # most recent match first, not the tail itself
                if ctx[s:s + n] == tail:
                    return ctx[s + n:s + n + k], None
        return [], None


class TruncatedLlama(nn.Module):
    """The target's first n_layer blocks, then its final norm and head: a self-draft that needs no extra weights
    (early exit, as in LayerSkip, but without the training that makes early layers predict well).
    Shares the target's parameters; forward_cached runs it like any Llama."""

    def __init__(self, model, n_layer):
        super().__init__()
        self.cfg = dict(model.cfg, num_hidden_layers=n_layer)
        self.embed_tokens = model.embed_tokens
        self.layers = model.layers[:n_layer]
        self.norm = model.norm
        self.lm_head = model.lm_head


class DraftProposer:
    """k autoregressive steps of a draft model with its own KV cache. temperature None: argmax (q a point mass);
    otherwise sample from softmax(logits / temperature) and return those distributions as q."""

    def __init__(self, model, max_len, temperature=None, generator=None):
        self.model = model
        self.temperature = temperature
        self.generator = generator
        self.cache = KVCache.for_model(model, 1, max_len, next(model.parameters()).dtype)
        self.cached = []                               # the tokens whose K/V the cache holds

    def propose(self, ctx, k):
        # Keep the cached prefix that still matches the context, but never the whole context.
        # The last context token is always fed again, so the first draft has logits to come from (milestone review).
        n = 0
        while n < min(len(self.cached), len(ctx) - 1) and self.cached[n] == ctx[n]:
            n += 1
        self.cache.len, self.cached = n, self.cached[:n]
        feed, out, Q = ctx[n:], [], []
        for _ in range(k):
            logits = forward_cached(self.model, torch.tensor([feed]), self.cache)[0, -1].float()
            self.cached += feed
            if self.temperature is None:
                d = int(logits.argmax())
            else:
                q = (logits / self.temperature).softmax(-1)
                d = int(torch.multinomial(q, 1, generator=self.generator))
                Q.append(q)
            out.append(d)
            feed = [d]
        return out, (None if self.temperature is None else Q)


# ---------------------------------------------------------------- the loop

@torch.inference_mode()
def speculative_generate(target, ids, n, proposer, k, temperature=None, generator=None, stats=None):
    """ids: (1, T) prompt. Emits n tokens; returns (1, T+n). temperature None: greedy, else sampling at that
    temperature (the proposer must use the same temperature for its q to be the right one).
    stats, if a dict, receives counts: steps, proposed, accepted, tested (drafts actually compared, i.e. up to and
    including the first rejection) and verify_len (how many steps verified each number of tokens).
    A step asks for at most (tokens still to emit - 1) drafts, so it never emits past n or reaches positions that
    plain decoding of n tokens would not (milestone review)."""
    if ids.size(0) != 1:
        raise ValueError("batch 1 only")
    ctx = ids[0].tolist()
    T = len(ctx)
    dtype = next(target.parameters()).dtype
    cache = KVCache.for_model(target, 1, T + n + k + 1, dtype)
    if T > 1:
        forward_cached(target, ids[:, :-1], cache)    # everything but the pending last token
    steps = proposed = accepted = tested = 0
    verify_len = {}
    while len(ctx) - T < n:
        kk = min(k, T + n - len(ctx) - 1)
        draft, Q = proposer.propose(ctx, kk) if kk > 0 else ([], None)
        draft = draft[:kk]
        Q = None if Q is None else Q[:len(draft)]
        start = cache.len
        logits = forward_cached(target, torch.tensor([ctx[-1:] + draft]), cache, last_only=False)[0].float()
        if temperature is None:
            m, tok = accept_greedy(draft, logits)
        else:
            P = (logits / temperature).softmax(-1)
            u = torch.rand(len(draft), generator=generator).tolist()
            m, dist = accept_sampled(draft, P, Q, u)
            tok = int(torch.multinomial(dist, 1, generator=generator))
        ctx += draft[:m] + [tok]
        cache.len = start + 1 + m                      # pending and the accepted drafts; the rest is discarded
        steps, proposed, accepted = steps + 1, proposed + len(draft), accepted + m
        tested += m + (m < len(draft))
        verify_len[len(draft) + 1] = verify_len.get(len(draft) + 1, 0) + 1
    if stats is not None:
        stats.update(steps=steps, proposed=proposed, accepted=accepted, tested=tested, verify_len=verify_len)
    return torch.tensor([ctx[:T + n]])
