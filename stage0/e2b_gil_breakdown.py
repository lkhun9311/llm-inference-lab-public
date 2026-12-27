"""E2b: re-check two unverified E2 explanations.
 (1) With 1 worker, why do processes take longer than threads for the same 16 jobs?
     -> time each job INSIDE the worker. If in-job time is equal, the gap is transfer overhead;
        if in-job time is longer in the process, the code itself ran slower there (core/clock).
 (2) Why 9.5x and not 16x with 16 processes?
     -> record in-job time and the CPU each job ran on; check whether jobs shared a physical core (SMT siblings)
        and whether in-job time grew when 16 ran at once (clock drop).
"""
import json, os, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

TASKS, LOOP = 16, 3_000_000

def cur_cpu():
    # field 39 of /proc/thread-self/stat = CPU the thread last ran on (Python has no sched_getcpu)
    with open("/proc/thread-self/stat") as f: return int(f.read().rsplit(")", 1)[1].split()[36])

def burn(_):
    t = time.perf_counter()
    x = 0
    for i in range(LOOP):
        x += i * i
    return time.perf_counter() - t, cur_cpu(), os.getpid()

def core_of(cpu):
    with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id") as f: return int(f.read())

def run(pool_cls, workers):
    with pool_cls(max_workers=workers) as ex:
        list(ex.map(burn, [0] * workers * 2))
        t = time.perf_counter(); res = list(ex.map(burn, range(TASKS))); wall = time.perf_counter() - t
    inside = [r[0] for r in res]; cores = [core_of(r[1]) for r in res]
    return {"wall_s": wall, "sum_inside_s": sum(inside), "median_job_s": statistics.median(inside),
            "max_job_s": max(inside), "distinct_cpus": len({r[1] for r in res}), "distinct_cores": len(set(cores)),
            "workers_seen": len({r[2] for r in res})}

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out = {"exp": "e2b", "python": sys.version.split()[0], "reps": reps, "rows": []}
    for kind, cls, w in (("thread", ThreadPoolExecutor, 1), ("process", ProcessPoolExecutor, 1), ("process", ProcessPoolExecutor, 16)):
        rs = [run(cls, w) for _ in range(reps)]
        out["rows"].append({"pool": kind, "workers": w, **{k: statistics.median(r[k] for r in rs) for k in rs[0]}})
    print(json.dumps(out))
