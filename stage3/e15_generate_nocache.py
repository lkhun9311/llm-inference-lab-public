"""E15: what does a generation loop cost without a KV cache?

Part A — one step = one forward over the whole sequence. Forward latency (batch 1) at
sequence length T, with logits for every position (full) vs the last position only.
Part B — a real loop: prompt of 16 tokens, 240 new greedy tokens (T reaches 256),
per-step wall time, compared with the sum predicted from Part A.
GPT-2 (124M) and SmolLM2-135M (Llama), fp32 and bf16, default torch threads.
Run: .venvs/lab/bin/python stage3/e15_generate_nocache.py > results/e15_generate_nocache.json
"""
import json, statistics, sys, time
import torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from models import GPT2, Llama, n_params

torch.manual_seed(0)
LENGTHS = [16, 32, 64, 128, 256, 512, 1024]
REPS = 7
PROMPT, NEW = 16, 240


@torch.inference_mode()
def fwd_ms(model, T):
    """full-logits and last-only forwards, interleaved; the one that goes first alternates per rep."""
    ids = torch.randint(0, 1000, (1, T))
    model(ids, last_only=False); model(ids, last_only=True)          # warm-up at this shape
    ts = {False: [], True: []}
    for r in range(REPS):
        for last_only in ((False, True) if r % 2 == 0 else (True, False)):
            t = time.perf_counter(); model(ids, last_only=last_only)
            ts[last_only].append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts[False]), ts[False], statistics.median(ts[True]), ts[True]


@torch.inference_mode()
def loop(model):
    ids = torch.randint(0, 1000, (1, PROMPT))
    steps = []
    for _ in range(NEW):
        t = time.perf_counter()
        nxt = model(ids, last_only=True)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        steps.append((time.perf_counter() - t) * 1e3)
    return steps


cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
out = {"experiment": "E15 generation without KV cache", "torch": torch.__version__,
       "cpu": cpu, "threads": torch.get_num_threads(), "loadavg_at_start": open("/proc/loadavg").read().split()[:3],
       "note": "one process on a shared desktop; no CPU pinning; one loop run per model",
       "lengths": LENGTHS, "reps": REPS,
       "loop": {"prompt_tokens": PROMPT, "new_tokens": NEW}}
for name, cls in [("gpt2", GPT2), ("smollm2_135m_llama", Llama)]:
    for dt in (torch.float32, torch.bfloat16):
        m = cls.from_hf(dtype=dt)
        key = f"{name}_{str(dt).removeprefix('torch.')}"
        r = {"params": n_params(m), "forward_ms": {}}
        for T in LENGTHS:
            full, full_all, last, last_all = fwd_ms(m, T)
            r["forward_ms"][T] = {"full_logits": round(full, 3), "last_only": round(last, 3),
                                  "full_samples": [round(x, 3) for x in full_all],
                                  "last_samples": [round(x, 3) for x in last_all]}
        steps = loop(m)
        lm = {T: v["last_only"] for T, v in r["forward_ms"].items()}
        # predicted loop time: interpolate last_only latency over T = 16..255
        def interp(T):
            lo = max(t for t in LENGTHS if t <= T); hi = min(t for t in LENGTHS if t >= T)
            return lm[lo] if lo == hi else lm[lo] + (lm[hi] - lm[lo]) * (T - lo) / (hi - lo)
        r["loop"] = {
            "total_s": round(sum(steps) / 1e3, 3),
            "predicted_total_s_from_forward": round(sum(interp(T) for T in range(PROMPT, PROMPT + NEW)) / 1e3, 3),
            "first_10_steps_ms": [round(x, 2) for x in steps[:10]],
            "last_10_steps_ms": [round(x, 2) for x in steps[-10:]],
            "median_first_20_ms": round(statistics.median(steps[:20]), 2),
            "median_last_20_ms": round(statistics.median(steps[-20:]), 2),
            "tokens_processed_no_cache": sum(range(PROMPT, PROMPT + NEW)),
            "tokens_processed_if_cached": PROMPT + NEW - 1,
        }
        out[key] = r
        del m
print(json.dumps(out, indent=1))
