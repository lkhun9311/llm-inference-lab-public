"""E2c: is the same Python job faster on some cores than others?
Pins this process to one logical CPU at a time (first thread of each physical core) and times one E2 job.
Run with nothing else heavy on the machine."""
import json, os, statistics, sys, time
LOOP = 3_000_000
def burn():
    x = 0
    for i in range(LOOP): x += i * i
def core_id(c): return int(open(f"/sys/devices/system/cpu/cpu{c}/topology/core_id").read())
seen, rows = set(), []
for cpu in sorted(os.sched_getaffinity(0)):
    cid = core_id(cpu)
    if cid in seen: continue
    seen.add(cid); os.sched_setaffinity(0, {cpu}); burn()
    ts = []
    for _ in range(7):
        t = time.perf_counter(); burn(); ts.append(time.perf_counter() - t)
    rows.append({"cpu": cpu, "core_id": cid, "median_job_s": statistics.median(ts)})
js = [r["median_job_s"] for r in rows]
print(json.dumps({"exp": "e2c", "python": sys.version.split()[0], "rows": rows, "fastest_s": min(js), "slowest_s": max(js), "spread_pct": (max(js) / min(js) - 1) * 100}))
