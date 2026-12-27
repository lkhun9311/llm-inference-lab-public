"""E30: vLLM vs SGLang on the same CPUs, the same model and the same requests — one client, a concurrency sweep.

Primary engine comparison (stage 14 design review, code reviews 1-2): `vllm bench serve`
(custom dataset from the manifest, /v1/completions, 512 in / 128 out, ignore_eos, temperature 0) against each engine on
cpuset 8-15; the client container and this process on CPUs 0-3 (the other CCD).
  engines   vLLM 0.27.1: --no-enable-prefix-caching --max-num-seqs 32 (auto binding: 7 OMP threads + 1 reserved)
            SGLang 0.5.23: --disable-radix-cache --max-running-requests 32 --max-total-tokens 65536
            (its own binding: 8 OMP threads; KV pool pinned at 65,536 tokens, below its start-up profile)
  points    concurrency 1, 2, 4, 8, 16, 32 (all <= the 32 seats); before each, c unmeasured warm-up requests at
            concurrency c; then N=200 measured requests
  pairing   3 repetitions. In a repetition both engines get the same concurrency order (shuffled per repetition, seed
            30) and, at each concurrency, the same preassigned slice — also on any retry: the engines see the same
            prompts in the same order. Engine order alternates (vLLM first in reps 1 and 3). Each (rep, engine) is a
            fresh server plus 4 warm-up requests.
  checks    bench.point(): tool result (n, lengths, 127 gaps), exact server counters (n + warm-ups, tokens, no cache
            hit, no preemption), monitor coverage, concurrency reached, no SGLang retraction — any defect stops the
            run; gauge checks over the active window, host checks over the client request envelope. Foreign CPU on 8-15 + siblings 24-31 above 0.6 CPU (idle
            background ~0.2) = dirty: retried on the same slice, 3 attempts; dirty three times is a problem (non-zero
            exit). Expected: 36 runs.
  output    per point: statistics recomputed from the per-request arrays (bench.tool_stats, the tool's own kept as
            `native`), every request's TTFT and TPOT (ms), achieved concurrency, interference; each server's identity.
            Server logs and redacted docker inspect go to ~/.cache/llmlab/stage14/e30_logs/ (a failed capture fails
            the run), copied to results/e30_logs/ afterwards.
usage (under a memory cap, see README): stage14/e30_sweep.py > results/e30_sweep.json
"""
import gzip
import os
import random
import sys
import time

import bench
import engines

HERE = os.path.dirname(os.path.abspath(__file__))
# outside the repo, so a run from a read-only snapshot can still write logs;
# copied into results/e30_logs/ after the run
LOGDIR = os.path.expanduser("~/.cache/llmlab/stage14/e30_logs")
CLIENT_CPUS, SERVER_CPUS = "0-3", "8-15"
POINTS = [1, 2, 4, 8, 16, 32]
N, REPS, FOREIGN_MAX = 200, 3, 0.6
ROWS = (1200, 4800)       # 3 reps x 6 points x 200 (E29: 0-1200, E31: 4800-6000)
WARM_ROWS = (8000, 14000)  # warm-up slices (E29: 6000-8000, E31: 14000-20000)
SEED = 30


def make(name):
    return engines.VLLM(cpuset=SERVER_CPUS, omp_cpus=list(range(8, 15)), reserved=[15]) if name == "vllm" else \
        engines.SGLang(cpuset=SERVER_CPUS)


def save_logs(e, tag):
    os.makedirs(LOGDIR, exist_ok=True)
    key = open(engines.KEYFILE).read().strip()
    for what, cmd in (("log", ["docker", "logs", e.container]), ("inspect", ["docker", "inspect", e.container])):
        r = engines.subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd[:2])} {e.container} failed: {r.stderr.strip()[-300:]}")
        text = (r.stdout + r.stderr).replace(key, "<api-key>")
        with gzip.open(os.path.join(LOGDIR, f"{tag}.{what}.gz"), "wt") as f:
            f.write(text)


def main():
    engines.on_signals()
    out = {"client_cpus": engines.pin_self(CLIENT_CPUS), "server_cpus": SERVER_CPUS, "n": N, "reps": REPS,
           "points": POINTS, "foreign_max_cpu": FOREIGN_MAX, "manifest_sha256": bench.MANIFEST_SHA,
           "bench_image": bench.BENCH_IMAGE, "servers": {}, "runs": [], "rejected": [], "order": []}
    bench.CLIENT["cpus"] = CLIENT_CPUS
    slot, warm = bench.layout(*ROWS, REPS, len(POINTS), N), bench.Region(*WARM_ROWS)
    rng, problems, exc = random.Random(SEED), [], None
    run_id = time.strftime("%Y%m%d-%H%M%S")
    try:
        for rep in range(1, REPS + 1):
            order = POINTS[:]
            rng.shuffle(order)
            out["order"].append([rep, order])
            for name in (("vllm", "sglang") if rep % 2 else ("sglang", "vllm")):
                e = make(name)
                for other in ("vllm", "sglang"):
                    if (err := make(other).stop()):
                        raise RuntimeError(err)
                e.start()
                srv = e.identify()
                tag = f"rep{rep}-{name}"
                out["servers"][tag] = srv
                bench.warm_up(e, f"e30-{run_id}-{tag}-start", warm.take(4), 4, "vllm")
                for c in order:
                    pi = POINTS.index(c)
                    r = bench.accepted(
                        f"e30-{run_id}-{tag}-c{c}", slot(rep, pi),
                        lambda label, start, c=c: bench.point(e, srv, label, start, N, c, warm.take(c),
                                                              foreign_max=FOREIGN_MAX),
                        out["rejected"], quiet=(srv["container_id"], "8-15", CLIENT_CPUS))
                    if r is None:
                        problems.append(f"{tag} c{c}: dirty (foreign CPU) in all {bench.ATTEMPTS} attempts")
                        print(f"{problems[-1]}", file=sys.stderr)
                        continue
                    r.update(rep=rep, engine=name)
                    out["runs"].append(r)
                    s = r["summary"]
                    print(f"{tag} c{c}: ttft p50 {s['median_ttft_ms']:.0f} p95 {s['p95_ttft_ms']:.0f} "
                          f"tpot p50 {s['median_tpot_ms']:.2f} thr {s['output_throughput']:.1f} tok/s "
                          f"running {r['monitor'].get('achieved_running_mean', 0):.2f} "
                          f"foreign {r['monitor'].get('foreign_cpu'):.2f}", file=sys.stderr)
                save_logs(e, f"{run_id}-{tag}")
                if (err := e.stop()):
                    raise RuntimeError(err)
        if len(out["runs"]) != REPS * 2 * len(POINTS):
            problems.append(f"{len(out['runs'])} accepted runs, expected {REPS * 2 * len(POINTS)}")
    except BaseException as x:  # noqa: BLE001 - interrupts and SIGTERM/SIGHUP too: both servers are stopped below
        exc = engines.labsrv.trace(x)
    finally:
        engines.defer_signals()   # nothing may cut the final stops short
        stop_errs = [err for err in (make("vllm").stop(), make("sglang").stop()) if err]
        if engines.DEFERRED:
            problems.append(f"signals {engines.DEFERRED} arrived during cleanup")
        engines.finish(out, exc, " | ".join(stop_errs) or None, problems)


if __name__ == "__main__":
    main()
