"""Two harness fixes from the stage 14 milestone review, on stubs.

No server, no Docker and no GPU: `engines` and `bench` are replaced by small stand-ins.
"""
import gzip
import json
import os
import runpy
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

STAGE14 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stage14")
sys.path.insert(0, STAGE14)


def fake_request(t_send):
    return {"ttft": 0.1, "tpot": 0.02, "e2e": 2.64, "events": 128, "completion_tokens": 128, "prompt_tokens": 512,
            "t_send": t_send, "empty_events": 0, "terminal_empty_token": False,
            "gaps": [0.02] * 127, "t_end": t_send + 2.64}


class TimerKeepsRawResults(unittest.TestCase):
    def timer_run(self, reqs, n=2):
        calls = []
        bench = types.ModuleType("bench")
        bench.stats = lambda *a: calls.append(a) or {}
        loadgen = types.ModuleType("loadgen")
        loadgen.run = lambda prompts, c, deadline: (reqs, [], 3.0)
        stubs = {"bench": bench, "engines": types.ModuleType("engines"), "loadgen": loadgen}
        with mock.patch.dict(sys.modules, stubs):
            sys.modules.pop("e31_tools", None)
            import e31_tools
            with tempfile.TemporaryDirectory() as d:
                st, _, _, problems = e31_tools.timer_run(None, n, 1)(d, ["p0", "p1"])
                with open(os.path.join(d, "timer_requests.json")) as f:
                    saved = json.load(f)
            sys.modules.pop("e31_tools", None)
        return st, problems, saved, calls

    def test_timer_run_writes_every_request(self):
        reqs = [fake_request(1.0), fake_request(1.5)]
        _, problems, saved, _ = self.timer_run(reqs)
        self.assertEqual(problems, [])
        self.assertEqual(saved, reqs)

    def test_timer_run_passes_milliseconds_and_the_request_envelope(self):
        # Code review (issue #7): bench.stats was a stub whose arguments nobody checked.
        reqs = [fake_request(1.0), fake_request(1.5)]
        st, _, _, calls = self.timer_run(reqs)
        (ttft, tpot, itl, e2e, duration), = calls
        self.assertEqual(ttft, [100.0, 100.0])
        self.assertEqual(tpot, [20.0, 20.0])
        self.assertEqual(itl, [20.0] * 254)
        self.assertEqual(e2e, [2640.0, 2640.0])
        self.assertAlmostEqual(duration, 1.5 + 2.64 - 1.0)   # first send to last end
        self.assertEqual(st["_envelope"], (1.0, 1.5 + 2.64))

    def test_rejected_run_is_still_saved(self):
        # The raw results are saved before any check, so a rejected run can be inspected.
        short = dict(fake_request(1.5), gaps=[0.02] * 126)
        for reqs, problem in (([fake_request(1.0), None], "1 of 2 requests missing"),
                              ([fake_request(1.0), short], "a request without exactly 127 token gaps")):
            with self.subTest(problem=problem):
                st, problems, saved, calls = self.timer_run(reqs)
                self.assertEqual((st, problems, calls), ({}, [problem], []))
                self.assertEqual(saved, reqs)


class SmokeFailsWhenCleanupFails(unittest.TestCase):
    def run_smoke(self, stop_error):
        runs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, runs)
        label = "x"
        os.makedirs(os.path.join(runs, label))
        with gzip.open(os.path.join(runs, label, "monitor.json.gz"), "wt") as f:
            json.dump({"host": [1, 2, 3], "gauges": []}, f)
        r = {"label": label, "dirty": False,
             "summary": {"median_ttft_ms": 1.0, "median_tpot_ms": 1.0, "output_throughput": 1.0,
                         "duration_source": "request envelope", "duration": 2.0},
             "monitor": {"envelope_s": 2.0, "window_s": 2.0, "gauge_window_start_minus_envelope_s": 0.0,
                         "envelope_end_minus_gauge_window_s": 0.0, "foreign_cpu": 0.0, "host_overhang_s": 0.1}}

        class Engine:
            def __init__(self, **kw):
                pass

            def start(self):
                pass

            def identify(self):
                return {}

            def stop(self):
                return stop_error

        engines = types.ModuleType("engines")
        engines.on_signals = engines.pin_self = lambda *a: None
        engines.VLLM = engines.SGLang = Engine
        bench = types.ModuleType("bench")
        bench.RUNS = runs
        bench.Region = lambda a, b: types.SimpleNamespace(take=lambda n: 0)
        bench.warm_up = lambda *a, **k: None
        bench.point = lambda *a, **k: r
        e31_tools = types.ModuleType("e31_tools")
        e31_tools.timer_point = lambda *a, **k: r
        with mock.patch.dict(sys.modules, {"engines": engines, "bench": bench, "e31_tools": e31_tools}), \
                mock.patch("builtins.print"):
            with self.assertRaises(SystemExit) as cm:
                runpy.run_path(os.path.join(STAGE14, "e31b_envelope_smoke.py"))
        return cm.exception.code

    def test_clean_stop_passes(self):
        self.assertEqual(self.run_smoke(None), 0)

    def test_failed_stop_fails(self):
        self.assertEqual(self.run_smoke("container still present after stop"), 1)


if __name__ == "__main__":
    unittest.main()
