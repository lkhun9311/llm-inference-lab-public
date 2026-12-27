"""E8 cross-check with numpy: a sequential float32 running sum (cumsum) should match the C++
fp32-accumulator rows; numpy's own float32 sum uses pairwise summation and should not drift."""
import json, numpy as np
out = {"exp": "e8_crosscheck", "numpy": np.__version__, "rows": []}
for name, v in (("fp16 input", np.float16(0.1)), ("fp32 input", np.float32(0.1))):
    x = np.full(10_000_000, np.float32(v), dtype=np.float32)
    out["rows"].append({"input": name, "sequential_fp32": float(np.cumsum(x, dtype=np.float32)[-1]),
                        "numpy_sum_fp32_pairwise": float(x.sum(dtype=np.float32))})
out["fp32_spacing_at_600000"] = float(np.spacing(np.float32(600000)))
out["fp16_spacing_at_256"] = float(np.spacing(np.float16(256)))
print(json.dumps(out))
