"""GPT-2 and Llama written from scratch in plain torch, loading Hugging Face safetensors.

No KV cache here (that is stage 4): every forward call sees the whole sequence.
Attention is written out (scores -> causal mask -> softmax -> weighted sum) instead of
calling F.scaled_dot_product_attention, so each step can be read and printed.
"""
import glob, json, math, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")


def snapshot(repo_id):
    """The one cached snapshot of repo_id. Its directory name is the Hub commit (see revision())."""
    d = sorted(glob.glob(f"{HF_HUB}/models--{repo_id.replace('/', '--')}/snapshots/*/"))
    if len(d) != 1:
        raise FileNotFoundError(f"{repo_id}: expected one snapshot in {HF_HUB}, found {len(d)}")
    return d[0]


def revision(repo_id):
    return os.path.basename(snapshot(repo_id).rstrip("/"))


def causal_attention(q, k, v, softmax_dtype=None):
    """q: (B, H, T, D), k/v: (B, H, T, D). Returns (B, H, T, D).
    No padding mask: every row is a real token (one unpadded prompt per call).
    softmax_dtype: None keeps q's dtype (as HF GPT-2 eager does); torch.float32 softmaxes
    in fp32 and casts back (as HF Llama eager does)."""
    T = q.size(-2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))          # (B, H, T, T)
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()   # position i sees 0..i
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(dim=-1, dtype=softmax_dtype).to(v.dtype) @ v


# ---------------------------------------------------------------- GPT-2

class GPT2Block(nn.Module):
    def __init__(self, d, n_head, eps):
        super().__init__()
        self.n_head = n_head
        self.ln_1 = nn.LayerNorm(d, eps=eps)
        self.c_attn = nn.Linear(d, 3 * d)      # q, k, v in one matmul
        self.attn_proj = nn.Linear(d, d)
        self.ln_2 = nn.LayerNorm(d, eps=eps)
        self.c_fc = nn.Linear(d, 4 * d)
        self.mlp_proj = nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = causal_attention(q, k, v).transpose(1, 2).reshape(B, T, C)
        x = x + self.attn_proj(y)                                       # pre-norm residual
        x = x + self.mlp_proj(F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh"))  # same formula as HF gelu_new, fused: E14c saw bf16 logits differ by up to 5 bf16 steps on its 3 CPU prompts
        return x


class GPT2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, eps = cfg["n_embd"], cfg["layer_norm_epsilon"]
        self.cfg = cfg
        self.wte = nn.Embedding(cfg["vocab_size"], d)
        self.wpe = nn.Embedding(cfg["n_positions"], d)
        self.h = nn.ModuleList(GPT2Block(d, cfg["n_head"], eps) for _ in range(cfg["n_layer"]))
        self.ln_f = nn.LayerNorm(d, eps=eps)

    def forward(self, idx, last_only=False):    # idx: (B, T) token ids
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.h:
            x = blk(x)
        x = self.ln_f(x)
        if last_only:                           # generation needs only the last position's logits
            x = x[:, -1:]
        return x @ self.wte.weight.T            # lm_head tied to the token embedding

    @classmethod
    def from_hf(cls, repo_id="openai-community/gpt2", dtype=torch.float32):
        path = snapshot(repo_id)
        cfg = json.load(open(path + "config.json"))
        with torch.device("meta"):
            model = cls(cfg)
        sd = load_file(path + "model.safetensors")
        out = {}
        for k, w in sd.items():
            k = k.removeprefix("transformer.")
            if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
                continue                       # causal-mask buffer, rebuilt in causal_attention
            # HF GPT-2 uses Conv1D: weight is (in, out). nn.Linear wants (out, in).
            if k.endswith(".weight") and any(p in k for p in ("c_attn", "c_proj", "c_fc")):
                w = w.t()
            k = k.replace(".attn.c_attn", ".c_attn").replace(".attn.c_proj", ".attn_proj")
            k = k.replace(".mlp.c_fc", ".c_fc").replace(".mlp.c_proj", ".mlp_proj")
            out[k] = w.to(dtype).contiguous()
        model.load_state_dict(out, strict=True, assign=True)
        return model.eval()


# ---------------------------------------------------------------- Llama

class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()                         # normalise in fp32, as HF and vLLM do
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(x.dtype)


def rope_cos_sin(T, head_dim, theta, device):
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    freqs = torch.outer(torch.arange(T, device=device).float(), inv_freq)   # (T, D/2)
    emb = torch.cat([freqs, freqs], dim=-1)                                  # (T, D)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """Neox / rotate-half style (rope_interleaved=false): pair i with i + D/2.
    cos/sin are built in fp32 and cast to x's dtype before the multiply, as HF Llama and
    vLLM's default path do (vLLM: rotary_embedding/base.py, cos_sin_cache cast to query dtype)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


class LlamaBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden_size"]
        self.n_head, self.n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = d // self.n_head
        self.input_layernorm = RMSNorm(d, cfg["rms_norm_eps"])
        self.q_proj = nn.Linear(d, self.n_head * self.hd, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.hd, d, bias=False)
        self.post_attention_layernorm = RMSNorm(d, cfg["rms_norm_eps"])
        self.gate_proj = nn.Linear(d, cfg["intermediate_size"], bias=False)
        self.up_proj = nn.Linear(d, cfg["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(cfg["intermediate_size"], d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # GQA: each group of n_head / n_kv query heads shares one k/v head
        rep = self.n_head // self.n_kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = causal_attention(q, k, v, softmax_dtype=torch.float32).transpose(1, 2).reshape(B, T, -1)
        x = x + self.o_proj(y)
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))   # SwiGLU


class Llama(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(LlamaBlock(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.lm_head = None if cfg.get("tie_word_embeddings") else \
            nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def forward(self, idx, last_only=False):
        x = self.embed_tokens(idx)
        hd = self.cfg["hidden_size"] // self.cfg["num_attention_heads"]
        cos, sin = rope_cos_sin(idx.size(1), hd, self.cfg["rope_theta"], idx.device)
        for blk in self.layers:
            x = blk(x, cos, sin)
        x = self.norm(x[:, -1:] if last_only else x)
        w = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return x @ w.T

    @classmethod
    def from_hf(cls, repo_id="HuggingFaceTB/SmolLM2-135M", dtype=torch.float32):
        path = snapshot(repo_id)
        cfg = json.load(open(path + "config.json"))
        assert not cfg.get("rope_scaling") and not cfg.get("attention_bias"), "not handled here"
        with torch.device("meta"):
            model = cls(cfg)
        out = {}
        for k, w in load_file(path + "model.safetensors").items():
            k = k.removeprefix("model.").replace(".self_attn.", ".").replace(".mlp.", ".")
            out[k] = w.to(dtype)
        model.load_state_dict(out, strict=True, assign=True)
        return model.eval()


def n_params(model):
    return sum(p.numel() for p in model.parameters())
