"""E10: the same matmul in fp32, bf16 and fp16 on this CPU.
Recorded per dtype: bytes per element, median time of C = A @ B (N x N), achieved GFLOP/s, and the error
against an fp64 reference (max and mean relative error of the output)."""
import json, statistics, sys, time, torch
N, REPS = 2048, 7
torch.manual_seed(0)
A64, B64 = torch.randn(N, N, dtype=torch.float64), torch.randn(N, N, dtype=torch.float64)
ref = A64 @ B64
out = {"exp": "e10", "torch": torch.__version__, "threads": torch.get_num_threads(), "cpu_capability": torch.backends.cpu.get_cpu_capability(), "n": N, "reps": REPS, "rows": []}
for dt in (torch.float32, torch.bfloat16, torch.float16):
    A, B = A64.to(dt), B64.to(dt)
    A @ B                                                     # warm-up
    ts = []
    for _ in range(REPS):
        t = time.perf_counter(); C = A @ B; ts.append(time.perf_counter() - t)
    s = statistics.median(ts)
    rel = ((C.double() - ref).abs() / ref.abs().clamp_min(1e-3))
    out["rows"].append({"dtype": str(dt).replace("torch.", ""), "bytes_per_elem": A.element_size(), "matrix_mib": A.nbytes / 2**20,
                        "median_s": s, "gflops": 2 * N**3 / s / 1e9, "max_rel_err": rel.max().item(), "median_rel_err": rel.median().item(),
                        "mean_abs_err": (C.double() - ref).abs().mean().item()})
print(json.dumps(out))
