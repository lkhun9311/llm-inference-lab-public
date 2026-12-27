"""E8 re-check: why do fp16-input (0.0999756) and fp32-input (0.1) give the same fp32 running sum?
For accumulator values across the range, record what one addition actually adds after rounding."""
import json, numpy as np
out = {"exp": "e8_rounding_trace", "rows": []}
for acc in (1000.0, 100000.0, 300000.0, 600000.0, 900000.0, 1050000.0):
    a = np.float32(acc)
    row = {"acc": acc, "fp32_spacing": float(np.spacing(a))}
    for name, x in (("fp16_input", np.float32(np.float16(0.1))), ("fp32_input", np.float32(0.1))):
        row[name + "_added"] = float(np.float32(a + x) - a)
    out["rows"].append(row)
print(json.dumps(out))
