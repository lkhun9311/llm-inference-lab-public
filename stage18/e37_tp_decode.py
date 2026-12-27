"""E37: does splitting the 124M model across processes make a decode step faster on this CPU, with the same total
number of threads?

openai-community/gpt2, fp32, prompt of 128 tokens, then 64 decode steps; batch 1 and 16.
Total threads fixed at 12: TP = 1 (stage 4 forward_cached in one process, 12 threads), and TP = 1, 2, 3, 4, 6 through
the TP code (12, 6, 4, 3, 2 threads per rank); the 12 heads rule out TP = 8. The TP = 1 run of the TP code checks that the code itself costs nothing extra.
Per configuration: median decode step time on rank 0, and the share of it spent inside all-reduce (24 per step).
All-reduce time on rank 0 includes waiting for slower ranks, so it is an upper bound on the communication itself.
Reps 3, configurations in a fixed order; background load is recorded, not controlled.
Run: MEM=12G run stage18/e37_tp_decode.py > results/e37_tp_decode.json
"""
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tp import Comm, TPShard, forward_tp, init_group, launch  # noqa: E402
from kvcache import KVCache, forward_cached  # noqa: E402
from models import GPT2, revision  # noqa: E402

REPO = "openai-community/gpt2"
TOTAL_THREADS = 12
PROMPT = 128
STEPS = 64
BATCHES = [1, 16]
REPS = 3


def decode_times(step, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        step()
        ts.append(time.perf_counter() - t0)
    return ts


def rank_main(rank, world, port, q, batch):
    torch.set_num_threads(TOTAL_THREADS // world)
    init_group(rank, world, port)
    full = GPT2.from_hf(REPO, dtype=torch.float32)
    s = TPShard(full, rank, world)
    del full
    comm = Comm(world)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 50257, (batch, PROMPT), generator=g)
    cache = s.cache(batch, PROMPT + STEPS)
    logits = forward_tp(s, ids, cache, comm)
    comm.calls, comm.seconds = 0, 0.0
    state = {"nxt": logits[:, -1].argmax(-1, keepdim=True)}

    def step():
        state["nxt"] = forward_tp(s, state["nxt"], cache, comm)[:, -1].argmax(-1, keepdim=True)
    ts = decode_times(step, STEPS)
    if rank == 0:
        q.put({"step_s": ts, "all_reduce_s": comm.seconds, "all_reduce_calls": comm.calls})


def single(batch):
    torch.set_num_threads(TOTAL_THREADS)
    m = GPT2.from_hf(REPO, dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 50257, (batch, PROMPT), generator=g)
    cache = KVCache.for_model(m, batch, PROMPT + STEPS, torch.float32)
    with torch.inference_mode():
        logits = forward_cached(m, ids, cache)
    state = {"nxt": logits[:, -1].argmax(-1, keepdim=True)}

    def step():
        with torch.inference_mode():
            state["nxt"] = forward_cached(m, state["nxt"], cache)[:, -1].argmax(-1, keepdim=True)
    return {"step_s": decode_times(step, STEPS), "all_reduce_s": 0.0, "all_reduce_calls": 0}


if __name__ == "__main__":
    out = {"experiment": "E37 tensor parallel decode step on CPU", "torch": torch.__version__,
           "revision": revision(REPO), "total_threads": TOTAL_THREADS, "prompt": PROMPT, "steps": STEPS,
           "reps": REPS, "loadavg_start": os.getloadavg(), "runs": []}
    for batch in BATCHES:
        for rep in range(REPS):
            for cfg, world in [("stage4_single", 1), ("tp", 1), ("tp", 2), ("tp", 3), ("tp", 4), ("tp", 6)]:
                r = single(batch) if cfg == "stage4_single" else launch(world, rank_main, batch)
                med = statistics.median(r["step_s"])
                row = {"batch": batch, "rep": rep, "config": cfg, "tp": world, "median_step_s": med,
                       "all_reduce_share": r["all_reduce_s"] / sum(r["step_s"]),
                       "all_reduce_calls": r["all_reduce_calls"], "step_s": r["step_s"]}
                out["runs"].append(row)
                print(batch, rep, cfg, world, round(med * 1e3, 2), "ms", round(row["all_reduce_share"], 3),
                      file=sys.stderr, flush=True)
    out["loadavg_end"] = os.getloadavg()
    print(json.dumps(out, indent=1))
