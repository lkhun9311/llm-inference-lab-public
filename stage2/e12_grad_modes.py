"""E12: default (autograd on) vs torch.no_grad() vs torch.inference_mode() for many small forward calls.
Two MLPs on a batch of 1 (like one decode token):
  large 1024 -> 4096 -> 1024 (33.6 MB of fp32 parameters per call) and small 64 -> 256 -> 64 (overhead-dominated).
The parameters require grad (as nn.Linear does), so the default mode records a graph.
Modes are interleaved in a rotating order across REPS rounds, so drift over time hits every mode;
every per-round sample is kept."""
import contextlib, json, statistics, time, torch
torch.manual_seed(0)
SIZES = {"large": (1024, 4096), "small": (64, 256)}
CALLS, REPS = 2000, 9
modes = {"default": contextlib.nullcontext, "no_grad": torch.no_grad, "inference_mode": torch.inference_mode}
names = list(modes)
out = {"exp": "e12", "torch": torch.__version__, "calls": CALLS, "reps": REPS, "order": "rotating per round", "rows": []}
for size, (d, h) in SIZES.items():
    mlp = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Linear(h, d)); x = torch.randn(1, d)
    samples = {n: [] for n in names}; last = {}
    for r in range(REPS):
        for k in range(len(names)):
            n = names[(r + k) % len(names)]
            with modes[n]():
                for _ in range(50): mlp(x)
                t = time.perf_counter()
                for _ in range(CALLS): y = mlp(x)
                samples[n].append((time.perf_counter() - t) / CALLS * 1e6)
                last[n] = y
    for n in names:
        s = samples[n]
        out["rows"].append({"size": size, "weight_bytes": sum(p.nbytes for p in mlp.parameters()), "mode": n,
                            "us_per_call": statistics.median(s), "us_min": min(s), "us_max": max(s), "samples_us": s,
                            "has_grad_fn": last[n].grad_fn is not None, "is_inference_tensor": last[n].is_inference()})
print(json.dumps(out))
