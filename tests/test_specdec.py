"""Stage 19 speculative decoding: the acceptance rules keep the target distribution exactly, and the loop with its
KV cache rollback emits what plain decoding would. Toy distributions and a tiny random Llama; no download."""

import itertools
import os
import sys
import unittest
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "stage19"))
from specdec import (DraftProposer, NgramProposer, TruncatedLlama, accept_greedy, accept_prob,  # noqa: E402
                     accept_sampled, speculative_generate)
from kvcache import generate_cached  # noqa: E402  (stage4, on the path through specdec)
from models import GPT2, Llama  # noqa: E402  (stage3, likewise)

V = 5


def dist(seed, zero=None):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(V, generator=g, dtype=torch.float64) + 0.05
    if zero is not None:
        p[zero] = 0                                   # a token the distribution never produces
    return p / p.sum()


def branches(draft, P, Q):
    """Every way one step can go: (weight, m, dist). Forcing u = 0 accepts and u = 1 rejects, so each branch runs
    the real accept_sampled; the weight is the probability of that accept/reject pattern."""
    out = []
    for j in range(len(draft) + 1):                   # j accepted, then reject at j (or bonus if j == k)
        w = 1.0
        for i in range(j):
            w *= accept_prob(P[i], None if Q is None else Q[i], draft[i])
        if j < len(draft):
            w *= 1 - accept_prob(P[j], None if Q is None else Q[j], draft[j])
        if w == 0:
            continue
        u = [0.0] * j + [1.0] * (len(draft) - j)
        m, d = accept_sampled(draft, P, Q, u)
        assert m == j
        out.append((w, m, d))
    return out


class AcceptanceKeepsTheTargetDistribution(unittest.TestCase):
    def test_greedy(self):
        P = torch.eye(V)[[2, 4, 1]]                   # argmaxes 2, 4, then bonus 1
        self.assertEqual(accept_greedy([2, 4], P), (2, 1))
        self.assertEqual(accept_greedy([2, 3], P), (1, 4))
        self.assertEqual(accept_greedy([0, 4], P), (0, 2))
        self.assertEqual(accept_greedy([], P[:1]), (0, 2))

    def test_one_token_exact(self):
        # P(first emitted = x) = sum over d ~ q of the step's law, for a sampled q and for a point mass
        for p, q in [(dist(1), dist(2)), (dist(3), dist(4, zero=0)), (dist(5, zero=3), dist(6))]:
            law = torch.zeros(V, dtype=torch.float64)
            for d in range(V):
                if q[d] == 0:                         # never drafted
                    continue
                for w, m, r in branches([d], torch.stack([p, p]), [q]):
                    law += q[d] * w * (torch.eye(V, dtype=torch.float64)[d] if m == 1 else r)
            self.assertTrue(torch.allclose(law, p, atol=1e-12, rtol=0), (law, p))
        p = dist(7)
        for d in range(V):                            # point mass q: the draft is always d
            law = torch.zeros(V, dtype=torch.float64)
            for w, m, r in branches([d], torch.stack([p, p]), None):
                law += w * (torch.eye(V, dtype=torch.float64)[d] if m == 1 else r)
            self.assertTrue(torch.allclose(law, p, atol=1e-12, rtol=0), (d, law, p))

    def test_three_tokens_exact_with_rejection_after_acceptance(self):
        # k = 2 drafts against a target whose distributions depend on the tokens before them.
        # One step emits up to three tokens (two drafts and the bonus); when it emits fewer, the next step emits the
        # rest from the target (exact by test_one_token_exact).
        # The joint law of the first three tokens must be p1(x1) p2[x1](x2) p3[x1, x2](x3), which covers a rejection
        # after an accepted draft and the bonus draw.
        p1 = dist(10)
        p2 = [dist(20 + a) for a in range(V)]
        p3 = [[dist(100 + 10 * a + b) for b in range(V)] for a in range(V)]
        want = torch.einsum("a,ab,abc->abc", p1, torch.stack(p2), torch.stack([torch.stack(r) for r in p3]))
        for point_mass in (False, True):
            q1 = dist(30)
            q2 = [dist(40 + a) for a in range(V)]
            law = torch.zeros(V, V, V, dtype=torch.float64)
            drafts = [(a, b) for a in range(V) for b in range(V)]
            if point_mass:
                drafts = [(1, 3)]                         # a deterministic proposer always says 1, 3
            for a, b in drafts:
                wq = 1.0 if point_mass else q1[a] * q2[a][b]
                P = torch.stack([p1, p2[a], p3[a][b]])
                Q = None if point_mass else [q1, q2[a]]
                for w, m, r in branches([a, b], P, Q):
                    if m == 2:                            # x1 = a, x2 = b, x3 the bonus
                        law[a, b] += wq * w * r
                    elif m == 1:                          # x1 = a, x2 from the residual, x3 from the next step
                        for x2 in range(V):
                            law[a, x2] += wq * w * r[x2] * p3[a][x2]
                    else:                                 # x1 from the residual, x2 and x3 from later steps
                        for x1 in range(V):
                            for x2 in range(V):
                                law[x1, x2] += wq * w * r[x1] * p2[x1][x2] * p3[x1][x2]
            self.assertTrue(torch.allclose(law, want, atol=1e-12, rtol=0), (point_mass, (law - want).abs().max()))


class AcceptanceThreshold(unittest.TestCase):
    def test_accept_exactly_below_the_ratio(self):
        # Code review (issue #7): u was only ever 0 or 1 in the tests, so the threshold itself was not pinned.
        p, q = dist(50), dist(51)
        d = next(i for i in range(V) if 0 < p[i] < q[i])     # a token accepted with probability strictly in (0, 1)
        a = (p[d] / q[d]).item()
        P = torch.stack([p, p])
        self.assertEqual(accept_sampled([d], P, [q], [a - 1e-9])[0], 1)
        self.assertEqual(accept_sampled([d], P, [q], [a + 1e-9])[0], 0)


class NgramLookup(unittest.TestCase):
    def test_proposals(self):
        prop = NgramProposer(n_min=1, n_max=3)
        self.assertEqual(prop.propose([1, 2, 3, 9, 1, 2, 3], 2)[0], [9, 1])        # longest match
        self.assertEqual(prop.propose([5, 2, 9, 5, 2, 8, 5, 2], 3)[0], [8, 5, 2])  # most recent of two matches
        self.assertEqual(prop.propose([4, 5, 6], 3)[0], [])                         # nothing repeats
        self.assertEqual(prop.propose([7], 3)[0], [])
        self.assertEqual(prop.propose([6, 6], 4)[0], [6])                           # up to the end only


def tiny_llama(seed=0):
    torch.manual_seed(seed)
    cfg = dict(vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=4,
               intermediate_size=64, rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True)
    m = Llama(cfg).eval()
    with torch.no_grad():
        for prm in m.parameters():
            prm.normal_(0, 0.5)                        # sharp logits, so near-ties that rounding could flip are rare
    return m


class LoopMatchesPlainDecoding(unittest.TestCase):
    def setUp(self):
        self.m = tiny_llama()
        self.ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]])
        self.n = 40
        self.want = generate_cached(self.m, self.ids, self.n)

    def test_greedy_matches_for_every_proposer_and_k(self):
        for k in (1, 2, 4, 8):
            proposers = {"ngram": NgramProposer(),
                         "draft2": DraftProposer(TruncatedLlama(self.m, 2), self.ids.size(1) + self.n + 2 * k),
                         "full": DraftProposer(TruncatedLlama(self.m, 4), self.ids.size(1) + self.n + 2 * k)}
            for name, prop in proposers.items():
                with self.subTest(k=k, proposer=name):
                    st = {}
                    got = speculative_generate(self.m, self.ids, self.n, prop, k, stats=st)
                    self.assertEqual(got.tolist(), self.want.tolist())
                    if name == "full":                # a draft identical to the target is never rejected
                        self.assertEqual(st["accepted"], st["proposed"])

    def test_one_prompt_token(self):
        ids = self.ids[:, :1]
        want = generate_cached(self.m, ids, 12)
        got = speculative_generate(self.m, ids, 12, DraftProposer(TruncatedLlama(self.m, 2), 40), 3)
        self.assertEqual(got.tolist(), want.tolist())

    def test_drafts_stop_at_the_requested_length(self):
        # milestone review: n = 1 with k = 4 used to verify positions past what plain decoding of n tokens reaches.
        # A GPT-2 with exactly T + n positions fails on any such access.
        torch.manual_seed(1)
        g2 = GPT2(dict(vocab_size=8, n_embd=16, n_head=2, n_layer=1, n_positions=16, layer_norm_epsilon=1e-5)).eval()
        ids = torch.tensor([[1, 2, 3, 4] * 3 + [1, 2, 3]])
        asked = []

        class Recording(NgramProposer):
            def propose(self, ctx, k):
                asked.append((len(ctx), k))
                return super().propose(ctx, k)
        for n in (1, 2, 3):
            st = {}
            got = speculative_generate(g2, ids[:, :16 - n], n, Recording(), 4, stats=st)
            self.assertEqual(got.tolist(), generate_cached(g2, ids[:, :16 - n], n).tolist())
            self.assertTrue(all(k <= 16 - c - 1 for c, k in asked if c <= 16), asked)
        self.assertNotIn(4, [k for _, k in asked])

    def test_reused_draft_proposer_on_the_same_prompt(self):
        # milestone review: a second run on the same prompt matched the whole context and fed the draft nothing.
        prop = DraftProposer(TruncatedLlama(self.m, 2), 80)
        first = speculative_generate(self.m, self.ids, 10, prop, 3)
        again = speculative_generate(self.m, self.ids, 10, prop, 3)
        self.assertEqual(first.tolist(), again.tolist())

    def test_stats_count_tested_drafts(self):
        st = {}
        speculative_generate(self.m, self.ids, self.n, NgramProposer(), 4, stats=st)
        self.assertLessEqual(st["accepted"], st["tested"])
        self.assertLessEqual(st["tested"], st["proposed"])
        self.assertEqual(sum(st["verify_len"].values()), st["steps"])
        self.assertEqual(sum((t - 1) * c for t, c in st["verify_len"].items()), st["proposed"])
        # a step tests at most one draft it does not accept, and only steps with drafts test any
        self.assertLessEqual(st["tested"] - st["accepted"], st["steps"] - st["verify_len"].get(1, 0))
        self.assertGreater(st["tested"], st["accepted"])

    def test_sampling_with_the_target_as_draft_accepts_everything(self):
        g = torch.Generator().manual_seed(0)
        prop = DraftProposer(TruncatedLlama(self.m, 4), 80, temperature=0.8, generator=g)
        st = {}
        out = speculative_generate(self.m, self.ids, 30, prop, 4, temperature=0.8, generator=g, stats=st)
        self.assertEqual(out.size(1), self.ids.size(1) + 30)
        self.assertEqual(st["accepted"], st["proposed"])

    def test_sampling_draws_each_step_from_the_distribution_acceptance_returns(self):
        # Code review (issue #7): with the target as its own draft nothing is ever rejected, so drawing the last
        # token from P_m instead of the residual passed every test.
        # Here a shallow draft and an n-gram lookup are rejected often; every draw after acceptance must use
        # exactly the distribution accept_sampled returned.
        import specdec
        for name, make in {"draft1": lambda g: DraftProposer(TruncatedLlama(self.m, 1), 80, 0.8, g),
                           "ngram": lambda g: NgramProposer()}.items():
            with self.subTest(proposer=name):
                g = torch.Generator().manual_seed(0)
                returned, drawn = [], []
                real_accept, real_multinomial = specdec.accept_sampled, torch.multinomial

                def accept(draft, P, Q, u):
                    m, d = real_accept(draft, P, Q, u)
                    returned.append((m, len(draft), d))
                    return m, d

                def multinomial(x, *a, **kw):
                    drawn.append(x)
                    return real_multinomial(x, *a, **kw)
                with mock.patch.object(specdec, "accept_sampled", accept), \
                        mock.patch.object(specdec.torch, "multinomial", multinomial):
                    speculative_generate(self.m, self.ids, 30, make(g), 4, temperature=0.8, generator=g)
                self.assertTrue(any(m < k for m, k, _ in returned), "no step rejected a draft")
                # The draft model's own draws are in `drawn` too.
                # Each returned distribution must be passed on as the same object.
                self.assertTrue(all(any(x is d for x in drawn) for _, _, d in returned))


if __name__ == "__main__":
    unittest.main()
