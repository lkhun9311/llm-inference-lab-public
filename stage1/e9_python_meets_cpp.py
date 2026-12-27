"""E9: calling C++ from Python.

Part A - the same sum of 10M float32 values: a Python for-loop inside a function, the same loop at
         module level (globals), the C++ extension
         (raw pointer over numpy's buffer), and numpy.sum.
Part B - does a C++ extension run in parallel from Python threads? 4 threads each call burn(n)
         (holds the GIL) or burn_nogil(n) (releases it). Compared with one call alone.
"""
import json, statistics, sys, threading, time
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "build")
import numpy as np, labext

def med(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)

a = np.random.default_rng(0).random(10_000_000, dtype=np.float32)
lst = a.tolist()
def py_loop():
    s = 0.0
    for x in lst: s += x
    return s
MODULE_LEVEL = "s = 0.0\nfor x in lst: s += x\n"   # same loop, but s and x are globals (dict lookups)
def py_loop_module_level():
    exec(MODULE_LEVEL, {"lst": lst})
partA = {"python_loop_s": med(py_loop, 3), "python_loop_module_level_s": med(py_loop_module_level, 3), "cpp_ext_s": med(lambda: labext.sum_f32(a)), "numpy_sum_s": med(lambda: a.sum(dtype=np.float64))}

N = 200_000_000
def threads(fn, k=4):
    ts = [threading.Thread(target=fn, args=(N,)) for _ in range(k)]
    t = time.perf_counter(); [x.start() for x in ts]; [x.join() for x in ts]; return time.perf_counter() - t
partB = {"one_call_s": med(lambda: labext.burn(N), 3),
         "four_threads_hold_gil_s": statistics.median(threads(labext.burn) for _ in range(3)),
         "four_threads_release_gil_s": statistics.median(threads(labext.burn_nogil) for _ in range(3))}
print(json.dumps({"exp": "e9", "python": sys.version.split()[0], "n_sum": a.size, "n_burn": N, "partA": partA, "partB": partB}))
