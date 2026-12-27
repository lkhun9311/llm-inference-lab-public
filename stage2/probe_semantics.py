"""Stage 2 review probes: check the torch behaviours the page states (torch 2.9.1+cpu)."""
import json, torch
x = torch.randn(4, 4)
with torch.inference_mode(): a = torch.ones(3)
p = torch.ones(3, requires_grad=True)
try:
    (p + a).sum().backward(); inf_in_backward = "ok"
except Exception as e:
    inf_in_backward = f"{type(e).__name__}: {e}"[:160]
try:
    with torch.inference_mode(): b = torch.ones(3)
    b.requires_grad_(True); inf_requires_grad = "ok"
except Exception as e:
    inf_requires_grad = f"{type(e).__name__}: {e}"[:160]
print(json.dumps({"exp": "probe_semantics", "torch": torch.__version__,
  "contiguous_on_contiguous_returns_self": x.contiguous() is x,
  "contiguous_on_transpose_new_ptr": x.t().contiguous().data_ptr() != x.data_ptr(),
  "default_mode_plain_tensor_has_grad_fn": (torch.ones(2) + 1).grad_fn is not None,
  "default_mode_requires_grad_input_has_grad_fn": (torch.ones(2, requires_grad=True) + 1).grad_fn is not None,
  "inference_tensor_used_in_backward_outside": inf_in_backward,
  "inference_tensor_requires_grad_outside": inf_requires_grad,
  "finfo_max": {str(d).replace("torch.", ""): torch.finfo(d).max for d in (torch.float32, torch.bfloat16, torch.float16)},
  "fp16_from": {str(v): str(torch.tensor(v, dtype=torch.float16).item()) for v in (65504.0, 65505.0, 65519.0, 65520.0, 70000.0)},
  "bf16_from": {str(v): str(torch.tensor(v, dtype=torch.bfloat16).item()) for v in (65520.0, 3.39e38, 3.4e38)}}))
