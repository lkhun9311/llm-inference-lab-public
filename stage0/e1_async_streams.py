"""E1: N streaming requests that wait on I/O. Sequential vs asyncio.gather.

Each request "generates" TOKENS tokens; each token waits TOKEN_WAIT seconds
(asyncio.sleep stands in for waiting on the GPU or the network).
"""
import asyncio, json, statistics, sys, time

N, TOKENS, TOKEN_WAIT = 100, 20, 0.010

async def stream(i):
    for _ in range(TOKENS):
        await asyncio.sleep(TOKEN_WAIT)
    return i

async def sequential():
    for i in range(N):
        await stream(i)

async def concurrent():
    await asyncio.gather(*(stream(i) for i in range(N)))

def timed(coro_fn):
    t = time.perf_counter(); asyncio.run(coro_fn()); return time.perf_counter() - t

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    seq = [timed(sequential) for _ in range(reps)]
    con = [timed(concurrent) for _ in range(reps)]
    print(json.dumps({"exp": "e1", "N": N, "tokens": TOKENS, "token_wait_s": TOKEN_WAIT,
        "ideal_sequential_s": N * TOKENS * TOKEN_WAIT, "ideal_concurrent_s": TOKENS * TOKEN_WAIT,
        "sequential_s": seq, "concurrent_s": con,
        "sequential_median_s": statistics.median(seq), "concurrent_median_s": statistics.median(con)}))
