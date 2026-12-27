"""E36: how long does a gloo all-reduce take, by message size and number of processes?

fp32 sum all-reduce of 2^0 .. 2^24 elements (4 B .. 64 MiB), world size 2, 4, 8, one thread per rank, on one PC
(loopback TCP, no network). Median of repeated calls after warm-up, timed on rank 0 between barriers.
Fit per world size: t = a + b * bytes (least squares in log-spaced sizes, squared residuals weighted by 1/t^2, i.e.
relative error, so small and large count alike); a is the per-call latency, 1/b the effective bandwidth.
A ring all-reduce moves 2(p-1)/p of the message per rank, so a ring bandwidth model predicts b grows with p only
through that factor.
Decode-sized messages are marked: one token's hidden state is 768 floats (3 KiB) for the 124M model.
Run: MEM=6G run stage18/e36_allreduce.py > results/e36_allreduce.json
"""
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tp import init_group, launch  # noqa: E402

EXPS = list(range(0, 25, 2))
WORLDS = [2, 4, 8]


def rank_main(rank, world, port, q):
    torch.set_num_threads(1)
    init_group(rank, world, port)
    rows = []
    for e in EXPS:
        n = 2 ** e
        x = torch.ones(n)
        dist.all_reduce(x)
        ok = bool(torch.all(x == world))                  # a sum of ones is the world size, everywhere
        reps = 200 if n <= 2 ** 14 else (40 if n <= 2 ** 20 else 8)
        for _ in range(5):                                # warm-up
            x.fill_(1.0 / world)
            dist.all_reduce(x)
        ts = []
        for _ in range(reps):
            x.fill_(1.0 / world)                          # outside the timed region; the sum stays 1
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(x)
            ts.append(time.perf_counter() - t0)
        rows.append({"elements": n, "bytes": 4 * n, "reps": reps, "median_s": statistics.median(ts),
                     "p10_s": sorted(ts)[len(ts) // 10], "p90_s": sorted(ts)[9 * len(ts) // 10], "sum_ok": ok})
    if rank == 0:
        q.put(rows)


def fit(rows):
    # weighted least squares for t = a + b * bytes, weights 1/t^2 (relative error)
    xs = [r["bytes"] for r in rows]
    ts = [r["median_s"] for r in rows]
    w = [1 / t ** 2 for t in ts]
    sw = sum(w)
    mx = sum(wi * x for wi, x in zip(w, xs)) / sw
    mt = sum(wi * t for wi, t in zip(w, ts)) / sw
    b = sum(wi * (x - mx) * (t - mt) for wi, x, t in zip(w, xs, ts)) / sum(wi * (x - mx) ** 2 for wi, x in zip(w, xs))
    a = mt - b * mx
    return {"latency_s": a, "s_per_byte": b, "bandwidth_GBps": (1 / b) / 1e9 if b > 0 else None,
            "max_rel_err": max(abs(a + b * x - t) / t for x, t in zip(xs, ts)),
            # the two ends read directly, in case one line does not fit both
            "smallest_message_s": ts[0], "largest_message_GBps": xs[-1] / ts[-1] / 1e9}


if __name__ == "__main__":
    out = {"experiment": "E36 gloo all-reduce cost", "torch": torch.__version__, "worlds": {},
           "loadavg_start": os.getloadavg()}
    for world in WORLDS:
        rows = launch(world, rank_main)
        out["worlds"][world] = {"rows": rows, "fit": fit(rows)}
        print(world, out["worlds"][world]["fit"], file=sys.stderr, flush=True)
    out["loadavg_end"] = os.getloadavg()
    print(json.dumps(out, indent=1))
