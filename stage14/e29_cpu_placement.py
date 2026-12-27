"""E29: how the CPU limit is expressed changes vLLM's thread placement — and its latency.

vLLM's CPU backend (VLLM_CPU_OMP_THREADS_BIND=auto) binds one OpenMP thread per physical core in the process's
affinity list, minus one reserved core (vllm/utils/ompmultiprocessing.py). A docker --cpus quota does not change the
affinity list, so stage 13's `--cpus 8` ran 15 threads on cores 0-14 under an 8-CPU quota.

The mechanism is reproduced inside the CPUs the benchmarks already use — physical cores 8-15, one CCD — so nothing
runs on cores 0-7 except the client (code reviews 2-4: a run on all 16 cores would compete with the other projects on
this PC). Stage 13's ratio, 15 OMP threads under an 8-CPU quota (~1.9 threads per CPU of quota), becomes 7 threads
under a 4-CPU quota (1.75).
Arms (fixed in advance; design-reconcile.md finding 4, code reviews 1-4):
  A  --cpuset 8-15 --cpus 4, auto            7 OMP threads on 8-14 (15 reserved) under a 4-CPU quota (oversubscribed)
  C  --cpuset 8-15 --cpus 4, OMP bind 8-11     4 OMP threads, same cpuset and quota
       A vs C changes only the OpenMP thread count: in vLLM 0.27.1 the "reserved" CPU (15 in A, none with an explicit
       list in C) is only excluded from the OpenMP list and logged (ompmultiprocessing.py:151,184) — no process is
       pinned to it — so in both arms every non-OpenMP thread may run anywhere in 8-15; auto and explicit binding
       both end in the same OMP_PLACES/KMP_AFFINITY setting (configure_omp_envs)
  B  --cpuset 8-12, auto                     4 OMP threads on 8-11 (12 reserved), no quota, everything on 8-12
       C vs B is the practical switch "quota -> cpuset": it removes the quota AND confines the non-OpenMP threads
       (API server, scheduler) to one reserved core instead of 8-15. Two factors, reported as such.
Stage 13's exact configuration (15 threads on all 16 cores under --cpus 8) is not rerun.
Per repetition (3, arm order shuffled with seed 29, every arm on a fresh server): 4 warm-up requests (the first one
compiles, ~40 s), then at concurrency 1 and 4: c unmeasured warm-up requests, then vllm bench with 200 requests.
Paired prompts: at a given repetition and concurrency all three arms — and any retry — use the same preassigned
slice, so the arms differ only in the server. Per run, over the active window (requests on the server): cgroup
cpu.stat deltas (nr_throttled, throttled_usec), every bench check, and foreign CPU on 8-15 + siblings 24-31 (client and
this process on 0-3). A dirty window (> 0.6 CPU) is retried on the same slice (3 attempts); a point dirty three times is
a problem (the run exits non-zero). Expected: 18 runs.

usage (under a memory cap, see README): stage14/e29_cpu_placement.py > results/e29_cpu_placement.json
"""
import random
import sys
import time

import bench
import engines

CLIENT_CPUS = "0-3"
N, WARM, REPS, SEED, FOREIGN_MAX = 200, 4, 3, 29, 0.6
POINTS = (1, 4)   # 4 = the quota and C/B's thread count
ARMS = {
    "A": dict(cpuset="8-15", quota=4, omp_cpus=list(range(8, 15)), reserved=[15]),
    "C": dict(cpuset="8-15", quota=4, env={"VLLM_CPU_OMP_THREADS_BIND": "8-11"}, omp_cpus=list(range(8, 12)),
              reserved=[]),   # an explicit bind list reserves nothing (smoke test: reserved_cpus=[])
    "B": dict(cpuset="8-12", omp_cpus=list(range(8, 12)), reserved=[12]),
}
ROWS = (0, 1200)         # measured slices: 3 reps x 2 points x 200 (E30: 1200-4800, E31: 4800-6000)
WARM_ROWS = (6000, 8000)  # warm-up slices (E30: 8000-14000, E31: 14000-20000)


def main():
    engines.on_signals()
    out = {"client_cpus": engines.pin_self(CLIENT_CPUS), "manifest_sha256": bench.MANIFEST_SHA,
           "bench_image": bench.BENCH_IMAGE, "n": N, "reps": REPS, "points": POINTS,
           "foreign_max_cpu": FOREIGN_MAX,
           "servers": {}, "runs": [], "rejected": [], "order": []}
    bench.CLIENT["cpus"] = CLIENT_CPUS
    slot, warm = bench.layout(*ROWS, REPS, len(POINTS), N), bench.Region(*WARM_ROWS)
    rng, problems, exc = random.Random(SEED), [], None
    run_id = time.strftime("%Y%m%d-%H%M%S")
    try:
        for rep in range(1, REPS + 1):
            order = list(ARMS)
            rng.shuffle(order)
            out["order"].append(order)
            for arm in order:
                e = engines.VLLM(**ARMS[arm])
                if (err := e.stop()):
                    raise RuntimeError(err)
                e.start()
                srv = e.identify()
                tag = f"rep{rep}-{arm}"
                out["servers"][tag] = srv
                bench.warm_up(e, f"e29-{run_id}-{tag}-start", warm.take(WARM), WARM, "vllm")
                for pi, c in enumerate(POINTS):
                    r = bench.accepted(
                        f"e29-{run_id}-{tag}-c{c}", slot(rep, pi),
                        lambda label, start, c=c: bench.point(e, srv, label, start, N, c, warm.take(c),
                                                              watch="8-15", foreign_max=FOREIGN_MAX),
                        out["rejected"], quiet=(srv["container_id"], "8-15", CLIENT_CPUS))
                    if r is None:
                        problems.append(f"{tag} c{c}: dirty (foreign CPU) in all {bench.ATTEMPTS} attempts")
                        print(f"{problems[-1]}", file=sys.stderr)
                        continue
                    r.update(rep=rep, arm=arm)
                    out["runs"].append(r)
                    s = r["summary"]
                    print(f"{tag} c{c}: ttft p50 {s['median_ttft_ms']:.0f} tpot p50 {s['median_tpot_ms']:.2f} "
                          f"throttled {(r['cpu_stat_delta'] or {}).get('nr_throttled')} periods "
                          f"foreign {r['monitor'].get('foreign_cpu'):.2f}", file=sys.stderr)
                if (err := e.stop()):
                    raise RuntimeError(err)
        if len(out["runs"]) != REPS * len(ARMS) * len(POINTS):
            problems.append(f"{len(out['runs'])} accepted runs, expected {REPS * len(ARMS) * len(POINTS)}")
    except BaseException as x:  # noqa: BLE001 - interrupts and SIGTERM/SIGHUP too: the server is stopped below
        exc = engines.labsrv.trace(x)
    finally:
        engines.defer_signals()   # nothing may cut the final stop short
        stop_err = engines.VLLM().stop()
        if engines.DEFERRED:
            problems.append(f"signals {engines.DEFERRED} arrived during cleanup")
        engines.finish(out, exc, stop_err, problems)


if __name__ == "__main__":
    main()
