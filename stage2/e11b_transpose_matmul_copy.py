"""E11b: does matmul with a transposed (non-contiguous) operand copy it first?

The profiler lists every aten op and allocation. If torch made the operand
contiguous, aten::contiguous / aten::clone / aten::copy_ and an extra 64 MiB
allocation would appear. Compared against an explicit .contiguous() baseline.
Run: .venvs/lab/bin/python stage2/e11b_transpose_matmul_copy.py > results/e11b_transpose_matmul_copy.json
"""
import json, torch
from torch.profiler import profile, ProfilerActivity

torch.manual_seed(0)
n = 4096
a = torch.randn(n, n); b = torch.randn(n, n)
at = a.t()
out = {"experiment": "E11b transposed operand in matmul", "n": n,
       "operand_bytes_mib": n * n * 4 / 2**20,
       "at_is_contiguous": at.is_contiguous(), "at_stride": list(at.stride()),
       "mkldnn_available": torch.backends.mkldnn.is_available(),
       "mkl_available": torch.backends.mkl.is_available(),
       "blas_info": [l.strip() for l in torch.__config__.show().splitlines() if "BLAS" in l or "LAPACK" in l]}
at @ b  # warm-up
for name, fn in [("transposed_view", lambda: at @ b),
                 ("explicit_contiguous", lambda: at.contiguous() @ b)]:
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    ops = {}
    for e in prof.events():
        ops.setdefault(e.name, {"count": 0, "alloc_mib": 0.0})
        ops[e.name]["count"] += 1
        ops[e.name]["alloc_mib"] += max(e.cpu_memory_usage, 0) / 2**20
    # alloc_mib is inclusive of child ops; aten::mm's 64 MiB is the output itself
    out[name] = {"ops": {k: v for k, v in ops.items() if not k.startswith("[memory]")}}
print(json.dumps(out, indent=1))
