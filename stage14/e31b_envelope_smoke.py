"""E31b smoke test of the client-envelope accounting: 16 requests at c=4 per tool and engine."""
import gzip, json, os, sys, time
import engines, bench, e31_tools
engines.on_signals(); engines.pin_self("0-3")
t = int(time.time()); W = bench.Region(18200, 19000)
ok = True


def show(tag, r):
    global ok
    m, s = r["monitor"], r["summary"]
    d = os.path.join(bench.RUNS, r["label"])
    dump = json.load(gzip.open(os.path.join(d, "monitor.json.gz"), "rt"))
    print(tag, "dirty", r["dirty"], "ttft", round(s["median_ttft_ms"], 1), "tpot", round(s["median_tpot_ms"], 2),
          "thr", round(s["output_throughput"], 1), s["duration_source"], "dur", round(s["duration"], 3),
          "env", round(m["envelope_s"], 3), "gauge win", round(m["window_s"], 3),
          "start diff", round(m["gauge_window_start_minus_envelope_s"], 3),
          "end diff", round(m["envelope_end_minus_gauge_window_s"], 3),
          "foreign", round(m["foreign_cpu"], 3), "client foreign", m.get("client_foreign_cpu"),
          "overhang", round(m["host_overhang_s"], 3), "dump host", len(dump["host"]), "gauges", len(dump["gauges"]))
    ok = ok and abs(s["duration"] - m["envelope_s"]) < 1e-9 and m["host_overhang_s"] <= 1.0 and len(dump["host"]) > 2


for name, e in (("B", engines.VLLM(cpuset="8-15", omp_cpus=list(range(8, 15)), reserved=[15])),
                ("S", engines.SGLang(cpuset="8-15"))):
    try:
        e.start(); srv = e.identify()
        bench.warm_up(e, f"s7-{name}-start-{t}", W.take(4), 4, "vllm")
        start = W.take(16)
        show(name + "-vllm", bench.point(e, srv, f"s7-{name}-p-{t}", start, 16, 4, W.take(4)))
        show(name + "-sgl", bench.point(e, srv, f"s7-{name}-s-{t}", start, 16, 4, W.take(4), tool="sglang"))
        show(name + "-timer", e31_tools.timer_point(e, srv, f"s7-{name}-t-{t}", start, 16, 4, W.take(4)))
    except Exception:
        import traceback; traceback.print_exc(); ok = False
    finally:
        err = e.stop()
        print(name, "stop", err)
        # A server left running is a failed test (milestone review, minor 1).
        if err:
            ok = False
print("SMOKE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
