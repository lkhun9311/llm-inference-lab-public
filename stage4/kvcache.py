"""A KV cache for the stage 3 from-scratch GPT-2 and Llama, without changing stage 3's code.

Without a cache, every generation step runs the whole sequence (stage 3 E15). With one, each layer keeps the keys
and values it already computed; a step computes q/k/v only for the new tokens, appends k/v, and attends over the
cache. Two phases fall out of this:
  prefill  the prompt's T tokens in one forward (fills the cache, produces the first next-token logits)
  decode   one token per forward, attending over everything cached so far

The cache is preallocated to max_len (one contiguous (B, H_kv, max_len, D) buffer per layer for K and for V) —
the simplest layout; E20 compares it with growing and paged layouts.
Llama keeps only its n_kv heads in the cache (GQA); they are repeated to n_head at attention time, so the cache is
n_head / n_kv times smaller than for full multi-head attention.
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage3"))
from models import GPT2, Llama, rope_cos_sin, apply_rope  # noqa: E402


class KVCache:
    """Contiguous, preallocated to max_len. Layouts share one interface: write(layer, start, k, v) stores the new
    tokens' K/V (B, H_kv, Tn, D) at positions start..; read(layer, end) returns K/V for positions 0..end-1."""

    def __init__(self, n_layer, batch, n_kv_head, head_dim, max_len, dtype):
        shape = (n_layer, batch, n_kv_head, max_len, head_dim)
        self.k = torch.zeros(shape, dtype=dtype)
        self.v = torch.zeros(shape, dtype=dtype)
        self.len = 0
        self.max_len = max_len

    def write(self, l, start, k, v):
        end = start + k.size(-2)
        self.k[l, :, :, start:end] = k
        self.v[l, :, :, start:end] = v

    def read(self, l, end):
        return self.k[l, :, :, :end], self.v[l, :, :, :end]

    def nbytes(self):
        return self.k.nbytes + self.v.nbytes

    @staticmethod
    def for_model(model, batch, max_len, dtype):
        if isinstance(model, GPT2):
            c = model.cfg
            return KVCache(c["n_layer"], batch, c["n_head"], c["n_embd"] // c["n_head"], max_len, dtype)
        c = model.cfg
        return KVCache(c["num_hidden_layers"], batch, c["num_key_value_heads"],
                       c["hidden_size"] // c["num_attention_heads"], max_len, dtype)


class GrowingCache:
    """No preallocation: each write concatenates onto the previous K/V, so every step reallocates and copies the
    whole cache so far (the naive layout)."""

    def __init__(self, n_layer, dtype):
        self.k = [None] * n_layer
        self.v = [None] * n_layer
        self.len = 0
        self.max_len = None
        self.dtype = dtype

    def write(self, l, start, k, v):
        # honour `start` like the other layouts: drop anything at or after it, then append (so rewinding cache.len and
        # writing again is correct — stage 4 review). The first write clones, so the cache never keeps a view into
        # the fused QKV projection (and its Q) alive.
        if self.k[l] is None or start == 0:
            self.k[l], self.v[l] = k.clone(memory_format=torch.contiguous_format), v.clone(memory_format=torch.contiguous_format)
            return
        if start > self.k[l].size(-2):
            raise ValueError(f"write at {start} past the end {self.k[l].size(-2)}")
        self.k[l] = torch.cat([self.k[l][..., :start, :], k], dim=-2)
        self.v[l] = torch.cat([self.v[l][..., :start, :], v], dim=-2)

    def read(self, l, end):
        return self.k[l][..., :end, :], self.v[l][..., :end, :]

    def nbytes(self):
        return sum(t.nbytes for t in self.k + self.v if t is not None)


class PagedCache:
    """PagedAttention's layout for one sequence (batch 1): K/V live in a shared pool of fixed-size blocks
    (n_blocks, H_kv, block, D) per layer; the sequence owns a block table (list of block ids), allocated one block
    at a time as it grows. read() gathers the table's blocks into contiguous K/V — a CPU stand-in for a paged
    attention kernel, which reads the blocks in place."""

    def __init__(self, n_layer, n_kv_head, head_dim, n_blocks, block, dtype):
        shape = (n_layer, n_blocks, n_kv_head, block, head_dim)
        self.k = torch.zeros(shape, dtype=dtype)
        self.v = torch.zeros(shape, dtype=dtype)
        self.block = block
        self.free = list(range(n_blocks))
        self.table = []
        self.len = 0
        self.max_len = None

    def write(self, l, start, k, v):
        if k.size(0) != 1:
            raise ValueError("PagedCache holds one sequence (batch 1); got batch %d" % k.size(0))
        end = start + k.size(-2)
        while len(self.table) * self.block < end:
            if not self.free:
                raise RuntimeError("block pool exhausted")
            self.table.append(self.free.pop(0))
        for p in range(start, end):                       # token p -> block table[p // block], slot p % block
            b, s = self.table[p // self.block], p % self.block
            self.k[l, b, :, s] = k[0, :, p - start]
            self.v[l, b, :, s] = v[0, :, p - start]

    def read(self, l, end):
        n = -(-end // self.block)
        idx = torch.tensor(self.table[:n])
        K = self.k[l, idx].permute(1, 0, 2, 3).reshape(1, self.k.size(2), n * self.block, -1)[:, :, :end]
        V = self.v[l, idx].permute(1, 0, 2, 3).reshape(1, self.v.size(2), n * self.block, -1)[:, :, :end]
        return K, V

    def reserved_tokens(self):
        return len(self.table) * self.block


def attend(q, K, V, start, softmax_dtype=None):
    """q: (B, H, Tn, D) for absolute positions start..start+Tn-1; K/V: (B, H, start+Tn, D).
    Query at position p sees keys 0..p (causal over the cached prefix plus the new tokens)."""
    Tn, Tk = q.size(-2), K.size(-2)
    scores = q @ K.transpose(-2, -1) / math.sqrt(q.size(-1))
    qpos = torch.arange(start, start + Tn).unsqueeze(1)
    kpos = torch.arange(Tk).unsqueeze(0)
    scores = scores.masked_fill(kpos > qpos, float("-inf"))
    return scores.softmax(-1, dtype=softmax_dtype).to(V.dtype) @ V


@torch.inference_mode()
def forward_cached(model, idx, cache, last_only=True):
    """idx: (B, Tn) new tokens at positions cache.len .. cache.len+Tn-1. Appends their K/V to the cache and returns
    logits (B, 1, V) for the last new token (or (B, Tn, V) if last_only=False)."""
    B, Tn = idx.shape
    start = cache.len
    if cache.max_len is not None and start + Tn > cache.max_len:
        raise ValueError(f"cache full: {start}+{Tn} > {cache.max_len}")
    end = start + Tn
    if isinstance(model, GPT2):
        x = model.wte(idx) + model.wpe(torch.arange(start, end))
        for l, blk in enumerate(model.h):
            C = x.size(-1)
            q, k, v = blk.c_attn(blk.ln_1(x)).split(C, dim=-1)
            q, k, v = (t.view(B, Tn, blk.n_head, C // blk.n_head).transpose(1, 2) for t in (q, k, v))
            cache.write(l, start, k, v)
            y = attend(q, *cache.read(l, end), start)
            x = x + blk.attn_proj(y.transpose(1, 2).reshape(B, Tn, C))
            x = x + blk.mlp_proj(F.gelu(blk.c_fc(blk.ln_2(x)), approximate="tanh"))
        x = model.ln_f(x[:, -1:] if last_only else x)
        logits = x @ model.wte.weight.T
    else:
        x = model.embed_tokens(idx)
        hd = model.cfg["hidden_size"] // model.cfg["num_attention_heads"]
        cos, sin = rope_cos_sin(end, hd, model.cfg["rope_theta"], idx.device)
        cos, sin = cos[start:end], sin[start:end]
        for l, blk in enumerate(model.layers):
            h = blk.input_layernorm(x)
            q = blk.q_proj(h).view(B, Tn, blk.n_head, blk.hd).transpose(1, 2)
            k = blk.k_proj(h).view(B, Tn, blk.n_kv, blk.hd).transpose(1, 2)
            v = blk.v_proj(h).view(B, Tn, blk.n_kv, blk.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            cache.write(l, start, k, v)
            rep = blk.n_head // blk.n_kv
            K, V = cache.read(l, end)
            K, V = K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1)
            y = attend(q, K, V, start, softmax_dtype=torch.float32)
            x = x + blk.o_proj(y.transpose(1, 2).reshape(B, Tn, -1))
            h = blk.post_attention_layernorm(x)
            x = x + blk.down_proj(F.silu(blk.gate_proj(h)) * blk.up_proj(h))
        x = model.norm(x[:, -1:] if last_only else x)
        w = model.embed_tokens.weight if model.lm_head is None else model.lm_head.weight
        logits = x @ w.T
    cache.len = end
    return logits


@torch.inference_mode()
def generate_cached(model, ids, n, max_len=None, dtype=None):
    """Greedy: prefill the prompt, then decode n-1 more tokens one at a time. Returns ids (B, T+n)."""
    B, T = ids.shape
    dtype = dtype or next(model.parameters()).dtype
    cache = KVCache.for_model(model, B, max_len or T + n, dtype)
    logits = forward_cached(model, ids, cache)                     # prefill
    out = [ids]
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(n):
        out.append(nxt)
        if len(out) - 1 == n:
            break
        logits = forward_cached(model, nxt, cache)                 # decode
        nxt = logits[:, -1].argmax(-1, keepdim=True)
    return torch.cat(out, dim=1)


def cache_bytes_formula(model, batch, tokens, bytes_per_elem):
    """2 (K and V) x layers x kv_heads x head_dim x tokens x batch x bytes."""
    c = model.cfg
    if isinstance(model, GPT2):
        layers, kv, hd = c["n_layer"], c["n_head"], c["n_embd"] // c["n_head"]
    else:
        layers, kv, hd = c["num_hidden_layers"], c["num_key_value_heads"], c["hidden_size"] // c["num_attention_heads"]
    return 2 * layers * kv * hd * tokens * batch * bytes_per_elem
