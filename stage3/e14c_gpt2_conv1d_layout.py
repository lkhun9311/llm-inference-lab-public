"""E14c: where does the remaining bf16 GPT-2 gap (E14: max |diff| 1.0, 1.0, 2.0) come from?

Two ways my GPT-2 differs from HF's in bf16:
  layout  HF keeps Conv1D weights as (in, out) and computes addmm(bias, x, W); mine transposes
          them once at load into nn.Linear (out, in).
  gelu    HF "gelu_new" evaluates 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))) op by op in the
          tensor's dtype; mine calls F.gelu(approximate="tanh"), one fused op.
2x2 variants of my model against HF bf16 eager, logits over every position of the 3 prompts.
The variant that matches HF exactly (0 elements differ) names the cause.
Run: .venvs/lab/bin/python stage3/e14c_gpt2_conv1d_layout.py > results/e14c_gpt2_conv1d_layout.json
"""
import json, math, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import GPT2, causal_attention, snapshot
from generate import PROMPTS

REPO = "openai-community/gpt2"
tok = AutoTokenizer.from_pretrained(snapshot(REPO))
ref = AutoModelForCausalLM.from_pretrained(snapshot(REPO), dtype=torch.bfloat16, attn_implementation="eager").eval()


def new_gelu(x):                                          # transformers.activations.NewGELUActivation
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def conv1d_style(lin):
    w_in_out = lin.weight.detach().t().contiguous()      # (in, out), as HF stores it
    def fwd(x):
        return torch.addmm(lin.bias, x.reshape(-1, x.size(-1)), w_in_out).view(*x.shape[:-1], -1)
    lin.forward = fwd


def use_new_gelu(blk):
    def fwd(x):                                          # GPT2Block.forward with new_gelu in place of F.gelu
        B, T, C = x.shape
        q, k, v = blk.c_attn(blk.ln_1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, blk.n_head, C // blk.n_head).transpose(1, 2) for t in (q, k, v))
        x = x + blk.attn_proj(causal_attention(q, k, v).transpose(1, 2).reshape(B, T, C))
        return x + blk.mlp_proj(new_gelu(blk.c_fc(blk.ln_2(x))))
    blk.forward = fwd


def build(layout, gelu):
    m = GPT2.from_hf(REPO, dtype=torch.bfloat16)
    for blk in m.h:
        if layout == "conv1d":
            for lin in (blk.c_attn, blk.attn_proj, blk.c_fc, blk.mlp_proj):
                conv1d_style(lin)
        if gelu == "new_gelu":
            use_new_gelu(blk)
    return m


def bf16_steps(a, b):
    """Elementwise distance in representable bf16 values (ULP steps). Maps each bf16 bit pattern
    to a monotonic integer (sign-magnitude -> two's-order), then subtracts."""
    def ordered(x):
        i = x.to(torch.bfloat16).view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return (ordered(a) - ordered(b)).abs()


variants = {f"{l}+{g}": build(l, g) for l in ("linear", "conv1d") for g in ("F.gelu", "new_gelu")}
out = {"experiment": "E14c GPT-2 bf16 gap: weight layout x gelu", "per_prompt": []}
for p in PROMPTS:
    ids = tok(p, return_tensors="pt").input_ids
    with torch.inference_mode():
        h = ref(ids).logits.float()
        lg = {k: m(ids).float() for k, m in variants.items()}
    row = {"prompt_tokens": ids.size(1), "elements": h.numel()}
    for k, a in lg.items():
        st = bf16_steps(a, h)
        row[k] = {"vs_hf_max_abs": (a - h).abs().max().item(), "vs_hf_elements_differ": int((a != h).sum()),
                  "vs_hf_max_bf16_steps": int(st.max()),
                  "vs_hf_elements_by_steps": {int(s): int((st == s).sum()) for s in st.unique().tolist() if s > 0}}
    row["linear_vs_conv1d_same_gelu_elements_differ"] = int((lg["linear+F.gelu"] != lg["conv1d+F.gelu"]).sum())
    out["per_prompt"].append(row)
print(json.dumps(out, indent=1))
