"""E13: size a 7B model without allocating it. Build a Llama-2-7B-shaped stack of nn.Linear/nn.Embedding
on the "meta" device (shapes and dtypes only, no memory), count parameters, and compute bytes per dtype.
Also time building the same stack on "meta" vs a real allocation of just one decoder layer on CPU,
and record process RSS before/after each (the meta model still has Python objects and tensor metadata)."""
import json, os, time, torch
def rss_mib():
    with open("/proc/self/statm") as f: return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
V, H, L, I = 32000, 4096, 32, 11008            # Llama-2-7B: vocab, hidden, layers, intermediate
def layer(): return torch.nn.ModuleList([torch.nn.Linear(H, H, bias=False) for _ in range(4)] +
                                        [torch.nn.Linear(H, I, bias=False), torch.nn.Linear(H, I, bias=False), torch.nn.Linear(I, H, bias=False)] +
                                        [torch.nn.RMSNorm(H), torch.nn.RMSNorm(H)])
def model(): return torch.nn.ModuleList([torch.nn.Embedding(V, H)] + [layer() for _ in range(L)] + [torch.nn.RMSNorm(H), torch.nn.Linear(H, V, bias=False)])
r0 = rss_mib(); t = time.perf_counter()
with torch.device("meta"): m = model()
meta_s = time.perf_counter() - t; r1 = rss_mib()
n = sum(p.numel() for p in m.parameters())
t = time.perf_counter(); one = layer(); one_layer_cpu_s = time.perf_counter() - t; r2 = rss_mib()
print(json.dumps({"exp": "e13", "torch": torch.__version__, "shape": {"vocab": V, "hidden": H, "layers": L, "intermediate": I},
    "params": n, "params_billion": n / 1e9, "device_of_a_param": str(next(m.parameters()).device),
    "gib": {"fp32": n * 4 / 2**30, "bf16": n * 2 / 2**30, "int8": n / 2**30, "int4": n / 2 / 2**30},
    "build_on_meta_s": meta_s, "rss_mib_before": r0, "rss_mib_after_meta_model": r1, "rss_mib_after_one_cpu_layer": r2, "build_one_layer_on_cpu_s": one_layer_cpu_s, "one_layer_params": sum(p.numel() for p in one.parameters())}))
