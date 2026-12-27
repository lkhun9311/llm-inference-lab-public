"""Tensor parallelism for the stage 3 models over torch.distributed (gloo, CPU), with the stage 4 KV cache.

Megatron-style split, per block:
  attention  q/k/v are column-parallel: rank r keeps heads [r*H/P, (r+1)*H/P) (and the matching KV heads under GQA),
             attends over them alone, and multiplies by its slice of the output projection's input columns
             (row-parallel). The partial outputs are summed with one all-reduce; the bias is added once, after it.
  MLP        the first projection(s) are column-parallel over the hidden channels (GELU, or SwiGLU's gate and up
             together, so the elementwise product stays local); the down projection is row-parallel; one all-reduce.
Embeddings, norms and the head stay replicated, so after each all-reduce every rank holds the same activations.
Each rank's KV cache holds only its own heads: cache memory per rank is 1/P.
"""
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage4"))
from kvcache import KVCache, attend  # noqa: E402
from models import GPT2, rope_cos_sin, apply_rope  # noqa: E402


class Comm:
    """All-reduce (sum) that also counts calls and the time spent inside them."""

    def __init__(self, world):
        self.world = world
        self.calls = 0
        self.seconds = 0.0

    def all_reduce(self, x):
        if self.world == 1:
            return x
        t0 = time.perf_counter()
        dist.all_reduce(x)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return x


def _rows(w, lo, hi):
    return w[lo:hi].clone()


def _cols(w, lo, hi):
    return w[:, lo:hi].clone()


class TPShard:
    """One rank's slice of a GPT2 or Llama model. Holds plain tensors; forward_tp runs it."""

    @torch.no_grad()
    def __init__(self, model, rank, world):
        # no_grad: a clone of a slice of a parameter would otherwise keep an autograd graph that holds the whole
        # original parameter alive, so deleting the full model would free nothing (milestone review).
        self.rank, self.world = rank, world
        self.dtype = next(model.parameters()).dtype
        self.gpt2 = isinstance(model, GPT2)
        c = model.cfg
        if self.gpt2:
            d, H = c["n_embd"], c["n_head"]
            self.H_kv = H
            ffn = 4 * d
        else:
            d, H, Hkv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
            self.H_kv = Hkv
            ffn = c["intermediate_size"]
        hd = d // H
        if H % world or self.H_kv % world or ffn % world:
            raise ValueError(f"heads {H}, kv heads {self.H_kv}, ffn {ffn} not divisible by {world}")
        self.d, self.hd = d, hd
        self.h_loc, self.kv_loc, self.f_loc = H // world, self.H_kv // world, ffn // world
        q0, q1 = rank * self.h_loc * hd, (rank + 1) * self.h_loc * hd
        k0, k1 = rank * self.kv_loc * hd, (rank + 1) * self.kv_loc * hd
        f0, f1 = rank * self.f_loc, (rank + 1) * self.f_loc
        self.layers = []
        if self.gpt2:
            self.wte, self.wpe, self.ln_f = model.wte, model.wpe, model.ln_f
            for b in model.h:
                W, bias = b.c_attn.weight, b.c_attn.bias         # rows: q (d), k (d), v (d)
                self.layers.append(dict(
                    ln_1=b.ln_1, ln_2=b.ln_2,
                    w_qkv=torch.cat([_rows(W, q0, q1), _rows(W, d + q0, d + q1), _rows(W, 2 * d + q0, 2 * d + q1)]),
                    b_qkv=torch.cat([bias[q0:q1], bias[d + q0:d + q1], bias[2 * d + q0:2 * d + q1]]).clone(),
                    w_o=_cols(b.attn_proj.weight, q0, q1), b_o=b.attn_proj.bias,
                    w_fc=_rows(b.c_fc.weight, f0, f1), b_fc=b.c_fc.bias[f0:f1].clone(),
                    w_down=_cols(b.mlp_proj.weight, f0, f1), b_down=b.mlp_proj.bias))
        else:
            self.embed, self.norm, self.cfg = model.embed_tokens, model.norm, c
            self.head = model.embed_tokens.weight if model.lm_head is None else model.lm_head.weight
            for b in model.layers:
                self.layers.append(dict(
                    ln_1=b.input_layernorm, ln_2=b.post_attention_layernorm,
                    w_q=_rows(b.q_proj.weight, q0, q1), w_k=_rows(b.k_proj.weight, k0, k1),
                    w_v=_rows(b.v_proj.weight, k0, k1), w_o=_cols(b.o_proj.weight, q0, q1),
                    w_gate=_rows(b.gate_proj.weight, f0, f1), w_up=_rows(b.up_proj.weight, f0, f1),
                    w_down=_cols(b.down_proj.weight, f0, f1)))

    def cache(self, batch, max_len, dtype=None):
        return KVCache(len(self.layers), batch, self.kv_loc, self.hd, max_len, dtype or self.dtype)

    def nbytes_sharded(self):
        return sum(t.nbytes for L in self.layers for t in L.values() if isinstance(t, torch.Tensor))


@torch.inference_mode()
def forward_tp(s, idx, cache, comm, last_only=True):
    """Same contract as stage 4 forward_cached, on one rank's shard. Every rank returns the same logits."""
    B, Tn = idx.shape
    start, end = cache.len, cache.len + idx.size(1)
    # As forward_cached: only bounded caches have a capacity; checked before anything is written.
    if cache.max_len is not None and end > cache.max_len:
        raise ValueError(f"cache full: {start}+{idx.size(1)} > {cache.max_len}")
    if s.gpt2:
        x = s.wte(idx) + s.wpe(torch.arange(start, end))
        for l, L in enumerate(s.layers):
            q, k, v = F.linear(L["ln_1"](x), L["w_qkv"], L["b_qkv"]).split(s.h_loc * s.hd, dim=-1)
            q, k, v = (t.view(B, Tn, s.h_loc, s.hd).transpose(1, 2) for t in (q, k, v))
            cache.write(l, start, k, v)
            y = attend(q, *cache.read(l, end), start).transpose(1, 2).reshape(B, Tn, -1)
            x = x + comm.all_reduce(F.linear(y, L["w_o"])) + L["b_o"]
            h = F.gelu(F.linear(L["ln_2"](x), L["w_fc"], L["b_fc"]), approximate="tanh")
            x = x + comm.all_reduce(F.linear(h, L["w_down"])) + L["b_down"]
        x = s.ln_f(x[:, -1:] if last_only else x)
        logits = x @ s.wte.weight.T
    else:
        x = s.embed(idx)
        cos, sin = rope_cos_sin(end, s.hd, s.cfg["rope_theta"], idx.device)
        cos, sin = cos[start:end], sin[start:end]
        rep = s.h_loc // s.kv_loc
        for l, L in enumerate(s.layers):
            h = L["ln_1"](x)
            q = F.linear(h, L["w_q"]).view(B, Tn, s.h_loc, s.hd).transpose(1, 2)
            k = F.linear(h, L["w_k"]).view(B, Tn, s.kv_loc, s.hd).transpose(1, 2)
            v = F.linear(h, L["w_v"]).view(B, Tn, s.kv_loc, s.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            cache.write(l, start, k, v)
            K, V = cache.read(l, end)
            K, V = K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1)
            y = attend(q, K, V, start, softmax_dtype=torch.float32).transpose(1, 2).reshape(B, Tn, -1)
            x = x + comm.all_reduce(F.linear(y, L["w_o"]))
            h = L["ln_2"](x)
            x = x + comm.all_reduce(F.linear(F.silu(F.linear(h, L["w_gate"])) * F.linear(h, L["w_up"]), L["w_down"]))
        x = s.norm(x[:, -1:] if last_only else x)
        logits = x @ s.head.T
    cache.len = end
    return logits


@torch.inference_mode()
def generate_tp(s, ids, n, comm, cache=None):
    """Greedy, like stage 4 generate_cached. Every rank picks the same token because its logits are identical.
    Pass an empty cache to inspect it afterwards; by default one of the exact size is allocated."""
    cache = cache if cache is not None else s.cache(ids.size(0), ids.size(1) + n)
    logits = forward_tp(s, ids, cache, comm)
    out = [ids]
    for i in range(n):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
        if i < n - 1:
            logits = forward_tp(s, nxt, cache, comm)
    return torch.cat(out, dim=1)


def init_group(rank, world, port):
    # Gloo's C++ code prints connection lines to stdout, which the experiments use for JSON.
    # Point this rank's stdout at stderr first.
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)


def free_port():
    import socket
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def _rank_entry(fn, rank, world, port, q, *args):
    # Leave the group together and close it before the process exits.
    # Exiting with gloo's threads still running sometimes aborted a rank with "terminate called without an active
    # exception" (exit code -6) after its work was done (seen once in CI).
    fn(rank, world, port, q, *args)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def launch(world, fn, *args):
    """Run fn(rank, world, port, queue, *args) in world spawned processes; return what rank 0 put on the queue.
    Put plain data (numbers, lists, numpy arrays), not tensors: torch passes a tensor's storage by a file
    descriptor that is gone once the rank exits."""
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    port = free_port()
    procs = [ctx.Process(target=_rank_entry, args=(fn, r, world, port, q) + args) for r in range(world)]
    for p in procs:
        p.start()
    # Poll instead of blocking on the queue, so a rank that dies before rank 0 reports fails the run.
    while q.empty():
        dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
        if dead:
            for p in procs:
                p.kill()
            raise RuntimeError(f"rank exit codes {dead}")
        time.sleep(0.05)
    res = q.get()
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode != 0]
    if bad:
        raise RuntimeError(f"rank exit codes {bad}")
    return res
