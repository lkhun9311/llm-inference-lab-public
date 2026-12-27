"""E10 support probe: which low-precision instructions does this CPU have, and which does torch's oneDNN use?"""
import json, torch
flags = set(open("/proc/cpuinfo").read().split())
print(json.dumps({"exp": "e10_support", "torch": torch.__version__,
    "cpu_flags": {f: f in flags for f in ("avx512f", "avx512_bf16", "avx512_fp16", "amx_bf16", "amx_fp16", "f16c", "avx_vnni")},
    "mkldnn_available": torch.backends.mkldnn.is_available(),
    "mkldnn_bf16_supported": torch.ops.mkldnn._is_mkldnn_bf16_supported(),
    "mkldnn_fp16_supported": torch.ops.mkldnn._is_mkldnn_fp16_supported()}))
