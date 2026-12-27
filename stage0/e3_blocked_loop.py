"""E3: one blocking CPU call inside the event loop delays every stream.

STREAMS clients each receive a token every TOKEN_WAIT seconds (inter-token gap ~ TPOT).
Meanwhile a request arrives that needs CPU_WORK of pure-Python work (think: tokenising a
long prompt). Three ways to run that work:
  inline   - called directly in the event loop
  thread   - loop.run_in_executor(ThreadPoolExecutor)  (still shares the GIL)
  process  - loop.run_in_executor(ProcessPoolExecutor) (separate interpreter, like vLLM's engine core)
Measured per stream: the largest gap between consecutive tokens (first-token wait excluded).
Reported: the max over streams, the min over streams (did *every* stream stall?), and p99 of all gaps.

usage: e3_blocked_loop.py [reps] [switch_interval_ms ...]   (thread mode is repeated per interval)
"""
import asyncio, json, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

STREAMS, TOKENS, TOKEN_WAIT = 50, 60, 0.010
LOOP = 6_000_000   # ~ a hundred ms of pure Python on one core

def cpu_work():
    x = 0
    for i in range(LOOP):
        x += i * i
    return x

async def stream(per_stream):
    await asyncio.sleep(TOKEN_WAIT)                 # first token: not an inter-token gap
    last, gaps = time.perf_counter(), []
    for _ in range(TOKENS - 1):
        await asyncio.sleep(TOKEN_WAIT)
        now = time.perf_counter(); gaps.append(now - last); last = now
    per_stream.append(gaps)

async def scenario(mode, pool):
    per_stream = []
    tasks = [asyncio.create_task(stream(per_stream)) for _ in range(STREAMS)]
    await asyncio.sleep(0.1)                         # streams are running
    t = time.perf_counter()
    if mode == "inline":
        cpu_work()
    elif mode != "none":
        await asyncio.get_running_loop().run_in_executor(pool, cpu_work)
    work_s = time.perf_counter() - t
    await asyncio.gather(*tasks)
    maxima = [max(g) for g in per_stream]
    allg = sorted(x for g in per_stream for x in g)
    return {"max_gap_ms": max(maxima) * 1e3, "min_stream_max_gap_ms": min(maxima) * 1e3,
            "p99_gap_ms": allg[int(len(allg) * 0.99) - 1] * 1e3, "p50_gap_ms": allg[len(allg) // 2] * 1e3,
            "gaps_counted": len(allg), "work_ms": work_s * 1e3}

def run(mode):
    pool = {"thread": ThreadPoolExecutor(1), "process": ProcessPoolExecutor(1)}.get(mode)
    if pool: pool.submit(int, 0).result()          # warm-up: start the worker before measuring
    try: return asyncio.run(scenario(mode, pool))
    finally:
        if pool: pool.shutdown()

def agg(mode, reps):
    rs = [run(mode) for _ in range(reps)]
    return {"mode": mode, "switch_interval_ms": sys.getswitchinterval() * 1e3, "reps": reps,
            **{k: statistics.median(r[k] for r in rs) for k in rs[0]}}

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    intervals = [float(x) for x in sys.argv[2:]] or [5.0]
    out = {"exp": "e3", "python": sys.version.split()[0], "gil_enabled": sys._is_gil_enabled(),
           "streams": STREAMS, "tokens": TOKENS, "token_wait_ms": TOKEN_WAIT * 1e3, "rows": []}
    for mode in ("none", "inline", "process"):
        out["rows"].append(agg(mode, reps))
    for ms in intervals:
        sys.setswitchinterval(ms / 1e3)
        out["rows"].append(agg("thread", reps))
    sys.setswitchinterval(0.005)
    print(json.dumps(out))
