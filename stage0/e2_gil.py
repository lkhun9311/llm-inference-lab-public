"""E2: CPU-bound pure-Python work. Threads vs processes under the GIL.

TASKS identical jobs; each burns the CPU in a Python loop. Wall time per worker count.
"""
import json, os, statistics, sys, sys as _s, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

TASKS, LOOP = 16, 3_000_000

def burn(_):
    x = 0
    for i in range(LOOP):
        x += i * i
    return x

def run(pool_cls, workers):
    with pool_cls(max_workers=workers) as ex:
        list(ex.map(burn, [0] * workers))          # warm-up: start the workers
        t = time.perf_counter(); list(ex.map(burn, range(TASKS))); return time.perf_counter() - t

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out = {"exp": "e2", "tasks": TASKS, "loop": LOOP, "cpus": os.cpu_count(), "reps": reps,
           "gil_enabled": _s._is_gil_enabled(), "python": _s.version.split()[0], "rows": []}
    for w in (1, 2, 4, 8, 16):
        th = statistics.median(run(ThreadPoolExecutor, w) for _ in range(reps))
        pr = statistics.median(run(ProcessPoolExecutor, w) for _ in range(reps))
        out["rows"].append({"workers": w, "threads_s": th, "processes_s": pr})
    print(json.dumps(out))
