"""E27: VLLM_CPU_KVCACHE_SPACE -> how many tokens fit, against the stage 4 formula; and what the container holds.

For KV budgets of 1, 2 and 3 GiB (container limit 10G, so the 3 GiB budget leaves room): restart the server via
serve.sh, check it is ours (labsrv.identify: label, pinned image, port, snapshot) and that its KV budget is the one
asked for, then read num_gpu_blocks and block_size from /metrics (vllm:cache_config_info; the CPU backend defaults to
128-token blocks), the "KV cache size" and "Maximum concurrency for M tokens per request" log lines (last 400 lines),
and compare with floor(budget / bytes_per_token) floored to whole blocks.
Qwen2.5-0.5B bf16: 2 x 24 layers x 2 kv heads x 64 x 2 B = 12,288 B/token.
Container memory: 3 docker stats samples, 5 s apart, after the server answered /v1/models, with /metrics showing 0
running and 0 waiting requests right before and after each sample (the enforced per-start API key plus client.py's
exclusive client lock mean only this process could have sent any); "idle after startup", not a steady-state claim. A failed or empty sample fails the row.
Exit status: non-zero if any budget failed to start or to give every observation, if the body raised, or if the
final stop failed (reported even when the body also failed).
Memory budget: run under a 12G memory cap, the whole run (this driver, small, plus the server). The
vLLM server it starts is a separate docker workload with its own hard limit 10G (serve.sh: --memory = --memory-swap,
admission check MemAvailable >= limit + 4 GiB, one container at a time — the previous one is stopped first).
Run: MEM=12G run stage13/e27_kv_capacity.py > results/e27_kv_capacity.json   (starts/stops the server itself)
"""
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labsrv  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PER_TOK = 2 * 24 * 2 * 64 * 2


def one(kv):
    err = labsrv.stop()
    if err:
        raise RuntimeError(err)
    r = labsrv.sh("start", MODEL, "--mem", "10G", "--kv", str(kv), "--cpus", "8")
    if r.returncode != 0:
        raise RuntimeError("start failed: " + r.stderr.strip()[-1200:])
    srv = labsrv.identify("10G", 8)
    if srv["kv_gib"] != kv:
        raise RuntimeError(f"container KV budget {srv['kv_gib']} != {kv}")
    ci = labsrv.cache_info()
    block, blocks = int(ci["block_size"]), int(ci["num_gpu_blocks"])
    log = subprocess.run(["docker", "logs", "--tail", "400", labsrv.NAME], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=30).stdout
    tm = re.search(r"KV cache size: ([\d,]+) tokens", log)
    cm = re.search(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", log)
    del log
    if not tm or not cm:
        raise RuntimeError(f"log lines missing from the last 400 lines: kv_size={bool(tm)} concurrency={bool(cm)}")
    mems = []
    for _ in range(3):
        time.sleep(5)
        labsrv.assert_idle("before a memory sample")
        s = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", labsrv.NAME],
                           capture_output=True, text=True, timeout=60)
        if s.returncode != 0 or not s.stdout.strip():
            raise RuntimeError(f"docker stats failed: {s.returncode} {s.stderr.strip()[-200:]}")
        labsrv.assert_idle("after a memory sample")
        mems.append(s.stdout.strip())
    formula = kv * 1024 ** 3 // PER_TOK // block * block
    return {"kv_gib": kv, "revision": srv["revision"], "block_size": block, "num_blocks": blocks,
            "metrics_tokens": blocks * block, "logged_tokens": int(tm.group(1).replace(",", "")),
            "formula_tokens_whole_blocks": formula, "metrics_minus_formula": blocks * block - formula,
            "max_concurrency_tokens_per_request": int(cm.group(1).replace(",", "")),
            "max_concurrency": float(cm.group(2)), "idle_mem_samples": mems}


rows, problems, exc = [], [], None
try:
    for kv in (1, 2, 3):
        try:
            rows.append(one(kv))
        except Exception as e:  # noqa: BLE001 - recorded per budget, and fails the run below
            labsrv.trace(e)
            rows.append({"kv_gib": kv, "error": repr(e)[-1500:]})
            problems.append(f"kv {kv} GiB: {e!r}"[:300])
except BaseException as e:  # noqa: BLE001 - e.g. KeyboardInterrupt: still stop and report
    exc = labsrv.trace(e)
labsrv.finish({"experiment": "E27 KV capacity", "bytes_per_token": PER_TOK, "rows": rows}, exc, labsrv.stop(), problems)
