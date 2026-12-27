"""E31: do the benchmark tools agree? vllm bench, sglang bench_serving and an independent timer on the same engine.

For each engine (the E30 configuration: cpuset 8-15, client and this process on 0-3) and concurrency 1 and 8, three
clients send the same set of 200 requests (one preassigned slice per rep/point, also on retries; prefix caching is
off on both engines and every run asserts zero prefix-cache hits, so a repeated prompt is computed again):
  vllm    `vllm bench serve` (bench.vllm_bench)          TTFT from the first chunk with `choices`
  sglang  `python3 -m sglang.bench_serving` sglang-oai   TTFT from the first chunk with non-empty text; it skips
          empty-text chunks, so on vLLM (which sometimes streams one; cause not established) two gaps can arrive
          as one, or an empty first/last token's time is lost (milestone review finding 2) — accepted for this tool only and counted as merged_gaps (first seen in run 2: 21 gaps, 14/200 requests)
  timer   stage14/loadgen.py (Python threads)            TTFT from the first event with `choices` (empty text
          included, as vllm bench; empty token events counted as empty_events)
Request bodies: the timer sends vllm bench's body field for field, so timer vs vllm bench differ only in the client.
SGLang's tool is compared as shipped: its body has best_of 1 and no stream_options.include_usage instead of
repetition_penalty / logprobs / include_usage (sglang/benchmark/serving.py:269-289) — a difference in the request as
well as the client. Order: vllm bench's dispatch order is verified (start_times); SGLang's tool loads the slice in
order (checked) but its send order is not observable; the timer's workers can swap two concurrent sends. So the
comparison is of the same request set, aggregate statistics — not request-by-request.
All three are summarized by the same code from their per-request arrays (bench.stats: TPOT = sum of the 127 gaps /
127, ITL = all gaps). Throughput duration and foreign-CPU acceptance: the client request envelope for every tool
(SGLang's tool through sglang_timestamps.py; re-review finding 1).
Each measured run is preceded by c unmeasured warm-up requests of the same client at the same concurrency.
3 repetitions; engine order alternates; tool order is a Latin square — repetition r uses ORDERS[r-1] at every
(engine, concurrency), so each tool runs first, second and third once (a dirty-window retry, after a 60 s cool-down,
adds a run out of that order; recorded as attempt > 1). Fresh server per (rep, engine).
Tolerance, fixed before the run (design-reconcile.md finding 6): per repetition, medians agree with vllm bench within
max(5 %, 3 ms) for TTFT and max(5 %, 1 ms) for TPOT. Reported as agree / disagree per pair and repetition — a
disagreement is a finding about the tools, not a failed run — except in rows marked retry_conditioned (either side
needed a dirty-window retry: it ran after an extra run and a cool-down, out of the Latin-square order), which are
reported separately and not attributed to the tools alone. Validity checks are E30's; any defect stops the run;
foreign-CPU retries as in E30. Expected: 36 runs, 24 agreement rows.
usage (under a memory cap, see README): stage14/e31_tools.py > results/e31_tools.json
"""
import json
import os
import random
import sys
import time

import bench
import engines
import loadgen

CLIENT_CPUS, SERVER_CPUS = "0-3", "8-15"
N, REPS, FOREIGN_MAX = 200, 3, 0.6
POINTS = (1, 8)
ORDERS = (("vllm", "sglang", "timer"), ("sglang", "timer", "vllm"), ("timer", "vllm", "sglang"))
ROWS = (4800, 6000)          # 3 reps x 2 points x 200 (E29: 0-1200, E30: 1200-4800)
WARM_ROWS = (14000, 20000)   # warm-up slices


def timer_run(e, n, c):
    def run(d, prompts):
        res, p, wall = loadgen.run(prompts, c, 3600)
        # Keep the raw per-request results, as the built-in tools keep theirs (milestone review, minor 2).
        # Saved before any check, so a rejected run can be inspected too.
        with open(os.path.join(d, "timer_requests.json"), "w") as f:
            json.dump(res, f)
        ok = [r for r in res if r]
        if len(ok) != n:
            p.append(f"{n - len(ok)} of {n} requests missing")
        if not p and any(len(r["gaps"]) != 127 for r in ok):
            p.append("a request without exactly 127 token gaps")
        if p:
            return {}, [], [], p
        ttft = [r["ttft"] * 1000 for r in ok]
        tpot = [r["tpot"] * 1000 for r in ok]
        itl = [g * 1000 for r in ok for g in r["gaps"]]
        e2e = [r["e2e"] * 1000 for r in ok]
        es, ee = min(r["t_send"] for r in ok), max(r["t_end"] for r in ok)
        st = bench.stats(ttft, tpot, itl, e2e, ee - es)
        st["_envelope"] = (es, ee)   # perf_counter in this process: the host's CLOCK_MONOTONIC
        st["empty_events"] = sum(r["empty_events"] for r in ok)
        st["duration_source"] = "request envelope"
        return st, ttft, tpot, []
    return run


def timer_point(e, srv, label, start, n, c, warm_start):
    """The timer's own warm-up (c requests at concurrency c, like the tools' warm-ups), then the measured run in
    bench.measure's frame (counters, monitor, all checks over the active window)."""
    d, wp = bench.slice_dir(f"{label}-warm", warm_start, c)
    c0 = bench.settled(e, f"before {label}-warm")
    _, _, _, p = timer_run(e, c, c)(d, wp)
    _, pc = bench.check_counters(c0, bench.settled(e, f"after {label}-warm"), c)
    if p + pc:
        raise bench.PointError(f"{label} timer warm-up: {(p + pc)[:3]}")
    return bench.measure(e, srv, label, start, n, c, timer_run(e, n, c), "timer", foreign_max=FOREIGN_MAX)


def agree(a, b, rel, abs_ms):
    return abs(a - b) <= max(rel * b, abs_ms)


def main():
    engines.on_signals()
    out = {"client_cpus": engines.pin_self(CLIENT_CPUS), "server_cpus": SERVER_CPUS, "n": N, "reps": REPS,
           "manifest_sha256": bench.MANIFEST_SHA, "bench_image": bench.BENCH_IMAGE, "orders": ORDERS,
           "tolerance": {"ttft": "max(5%, 3 ms)", "tpot": "max(5%, 1 ms)", "reference": "vllm bench"},
           "servers": {}, "runs": [], "rejected": [], "agreement": []}
    bench.CLIENT["cpus"] = CLIENT_CPUS
    slot, warm = bench.layout(*ROWS, REPS, len(POINTS), N), bench.Region(*WARM_ROWS)
    problems, exc = [], None
    run_id = time.strftime("%Y%m%d-%H%M%S")
    try:
        for rep in range(1, REPS + 1):
            for name in (("vllm", "sglang") if rep % 2 else ("sglang", "vllm")):
                e = engines.VLLM(cpuset=SERVER_CPUS, omp_cpus=list(range(8, 15)), reserved=[15]) if name == "vllm" else \
                    engines.SGLang(cpuset=SERVER_CPUS)
                for other in (engines.VLLM(), engines.SGLang()):
                    if (err := other.stop()):
                        raise RuntimeError(err)
                e.start()
                srv = e.identify()
                tag = f"rep{rep}-{name}"
                out["servers"][tag] = srv
                bench.warm_up(e, f"e31-{run_id}-{tag}-start", warm.take(4), 4, "vllm")
                for pi, c in enumerate(POINTS):
                    got = {}
                    for tool in ORDERS[rep - 1]:
                        label = f"e31-{run_id}-{tag}-c{c}-{tool}"
                        if tool == "timer":
                            fn = lambda lb, start, c=c: timer_point(e, srv, lb, start, N, c, warm.take(c))
                        else:
                            fn = lambda lb, start, c=c, tool=tool: bench.point(e, srv, lb, start, N, c, warm.take(c),
                                                                               tool=tool, foreign_max=FOREIGN_MAX)
                        r = bench.accepted(label, slot(rep, pi), fn, out["rejected"],
                                           quiet=(srv["container_id"], "8-15", CLIENT_CPUS))
                        if r is None:
                            problems.append(f"{label}: dirty (foreign CPU) in all {bench.ATTEMPTS} attempts")
                            print(f"{problems[-1]}", file=sys.stderr)
                            continue
                        r.update(rep=rep, engine=name)
                        out["runs"].append(r)
                        got[tool] = (r["summary"], r["attempt"])
                        print(f"{label}: ttft p50 {r['summary']['median_ttft_ms']:.1f} tpot p50 "
                              f"{r['summary']['median_tpot_ms']:.2f} merged gaps "
                              f"{r['summary'].get('merged_gaps', 0)} empty events {r['summary'].get('empty_events', 0)}", file=sys.stderr)
                    for tool in ("sglang", "timer"):
                        if tool in got and "vllm" in got:
                            (s, a1), (ref, a0) = got[tool], got["vllm"]
                            out["agreement"].append({
                                "rep": rep, "engine": name, "c": c, "tool": tool, "attempts": [a1, a0],
                                "retry_conditioned": a1 > 1 or a0 > 1,
                                "merged_gaps": s.get("merged_gaps", 0),
                                "empty_events": s.get("empty_events", 0),
                                "ttft_ms": [s["median_ttft_ms"], ref["median_ttft_ms"]],
                                "tpot_ms": [s["median_tpot_ms"], ref["median_tpot_ms"]],
                                "ttft_agree": agree(s["median_ttft_ms"], ref["median_ttft_ms"], 0.05, 3),
                                "tpot_agree": agree(s["median_tpot_ms"], ref["median_tpot_ms"], 0.05, 1)})
                if (err := e.stop()):
                    raise RuntimeError(err)
        if len(out["runs"]) != REPS * 2 * len(POINTS) * 3 or len(out["agreement"]) != REPS * 2 * len(POINTS) * 2:
            problems.append(f"{len(out['runs'])} runs / {len(out['agreement'])} agreement rows, expected "
                            f"{REPS * 2 * len(POINTS) * 3} / {REPS * 2 * len(POINTS) * 2}")
    except BaseException as x:  # noqa: BLE001 - interrupts and SIGTERM/SIGHUP too: both servers are stopped below
        exc = engines.labsrv.trace(x)
    finally:
        engines.defer_signals()   # nothing may cut the final stops short
        stop_errs = [err for err in (engines.VLLM().stop(), engines.SGLang().stop()) if err]
        if engines.DEFERRED:
            problems.append(f"signals {engines.DEFERRED} arrived during cleanup")
        engines.finish(out, exc, " | ".join(stop_errs) or None, problems)


if __name__ == "__main__":
    main()
