"""Stage 18 tensor parallelism: two gloo processes on tiny random models give the single-process logits and tokens."""

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "stage18"))
from tp import Comm, TPShard, forward_tp, generate_tp, init_group, launch  # noqa: E402
from kvcache import KVCache, forward_cached, generate_cached  # noqa: E402  (stage4, via tp)
from models import GPT2, Llama  # noqa: E402  (stage3, likewise)

IDS = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
N = 12


def tiny(kind):
    torch.manual_seed(0)
    if kind == "gpt2":
        m = GPT2(dict(vocab_size=64, n_embd=32, n_head=4, n_layer=2, n_positions=64, layer_norm_epsilon=1e-5))
    elif kind == "llama_kv2":
        # Two KV heads per rank at world 2, so each rank's GQA grouping (q head i uses KV head i // rep) is tested.
        m = Llama(dict(vocab_size=64, hidden_size=32, num_attention_heads=8, num_key_value_heads=4,
                       num_hidden_layers=2, intermediate_size=64, rms_norm_eps=1e-5, rope_theta=10000.0,
                       tie_word_embeddings=False))
    else:
        m = Llama(dict(vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                       num_hidden_layers=2, intermediate_size=64, rms_norm_eps=1e-5, rope_theta=10000.0,
                       tie_word_embeddings=False))
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.5)                         # biases too, so a bias added P times would show
    return m.eval()


def rank_main(rank, world, port, q, kind):
    torch.set_num_threads(1)
    init_group(rank, world, port)
    s = TPShard(tiny(kind), rank, world)
    comm = Comm(world)
    cache = s.cache(1, IDS.size(1) + 1)
    prefill = forward_tp(s, IDS, cache, comm, last_only=False)
    tokens = generate_tp(s, IDS, N, comm)
    if rank == 0:
        # numpy, not tensors: torch shares tensor storage through a file descriptor that dies with this process
        q.put((prefill.numpy(), tokens.numpy(), comm.calls, s.kv_loc))


class TwoRanksMatchOneProcess(unittest.TestCase):
    def check(self, kind):
        m = tiny(kind)
        with torch.inference_mode():
            want_logits = forward_cached(m, IDS, KVCache.for_model(m, 1, IDS.size(1) + 1, torch.float32),
                                         last_only=False)
        want_tokens = generate_cached(m, IDS, N)
        logits, tokens, calls, kv_loc = launch(2, rank_main, kind)
        logits, tokens = torch.from_numpy(logits), torch.from_numpy(tokens)
        self.assertTrue(torch.allclose(logits, want_logits, atol=1e-4, rtol=0), (logits - want_logits).abs().max())
        self.assertEqual(tokens.tolist(), want_tokens.tolist())
        # two all-reduces per block, for the prefill and for each of the generation's forwards (1 + N - 1)
        self.assertEqual(calls, 2 * 2 * (1 + 1 + N - 1))
        self.assertEqual(kv_loc, {"gpt2": 2, "llama": 1, "llama_kv2": 2}[kind])

    def test_gpt2(self):
        self.check("gpt2")

    def test_llama_gqa(self):
        self.check("llama")

    def test_llama_gqa_two_kv_heads_per_rank(self):
        # Code review (issue #7): with one KV head per rank, repeat and repeat_interleave give the same heads.
        self.check("llama_kv2")

    def test_one_rank_matches_forward_cached(self):
        # The world 1 path holds every KV head, so the grouping is checked without spawning processes.
        for kind in ("llama", "llama_kv2"):
            with self.subTest(kind=kind):
                m = tiny(kind)
                s = TPShard(m, 0, 1)
                got = forward_tp(s, IDS, s.cache(1, IDS.size(1)), Comm(1), last_only=False)
                with torch.inference_mode():
                    want = forward_cached(m, IDS, KVCache.for_model(m, 1, IDS.size(1), torch.float32),
                                          last_only=False)
                self.assertTrue(torch.allclose(got, want, atol=1e-5, rtol=0), (got - want).abs().max())

    def test_shards_do_not_keep_the_full_weights(self):
        # milestone review: cloned slices of parameters kept autograd graphs holding the originals alive.
        import gc
        import weakref
        m = tiny("gpt2")
        ref = weakref.ref(m.h[0].c_fc.weight)
        s = TPShard(m, 0, 2)
        del m
        gc.collect()
        self.assertIsNone(ref(), "the full parameter is still alive after sharding")
        # the sliced tensors carry no autograd graph (the replicated biases are the model's own parameters)
        sliced = [t for L in s.layers for k, t in L.items() if k not in ("b_o", "b_down") and isinstance(t, torch.Tensor)]
        self.assertTrue(sliced)
        self.assertFalse(any(t.requires_grad or t.grad_fn is not None for t in sliced))

    def test_cache_overflow_is_refused(self):
        # milestone review: a write past the end used to slice to nothing and return wrong logits.
        s = TPShard(tiny("llama"), 0, 1)
        cache = s.cache(1, IDS.size(1))
        forward_tp(s, IDS, cache, Comm(1))
        with self.assertRaises(ValueError):
            forward_tp(s, IDS[:, :1], cache, Comm(1))
        self.assertEqual(cache.len, IDS.size(1))

    def test_unbounded_cache_works(self):
        # milestone review: the overflow check compared against max_len = None and failed for growing caches.
        from kvcache import GrowingCache
        s = TPShard(tiny("llama"), 0, 1)
        fixed, grow = s.cache(1, IDS.size(1) + 1), GrowingCache(len(s.layers), torch.float32)
        a = torch.cat([forward_tp(s, IDS, fixed, Comm(1)), forward_tp(s, IDS[:, :1], fixed, Comm(1))], dim=1)
        b = torch.cat([forward_tp(s, IDS, grow, Comm(1)), forward_tp(s, IDS[:, :1], grow, Comm(1))], dim=1)
        self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=0))

    def test_cache_follows_the_model_dtype(self):
        m = tiny("gpt2").to(torch.bfloat16)
        s = TPShard(m, 0, 1)
        self.assertEqual(s.cache(1, 4).k.dtype, torch.bfloat16)
        self.assertEqual(generate_tp(s, IDS, 2, Comm(1)).shape, (1, IDS.size(1) + 2))

    def test_indivisible_heads_are_refused(self):
        with self.assertRaises(ValueError):
            TPShard(tiny("gpt2"), 0, 3)


if __name__ == "__main__":
    unittest.main()
