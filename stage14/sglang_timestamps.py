"""Run SGLang's bench_serving and keep each request's client-side start and end time.

The tool already measures them (RequestFuncOutput.start_time = time.perf_counter() at send, .latency at the last chunk)
but does not write them out. This wrapper replaces the "sglang-oai" entry of ASYNC_REQUEST_FUNCS with a thin wrapper
that records (start_time, start_time + latency, perf_counter() on return) per request, then runs the tool's own
cli_main() unchanged. bench_serving looks the function up in that dict when the benchmark starts (serving.py:1408), so
the replacement takes effect for every request. Mounted read-only into the client container by bench.sglang_bench.
time.perf_counter() is CLOCK_MONOTONIC on Linux and containers share it with the host, so these times are in the same
clock as the host monitor; bench.measure() checks that they fall inside the docker call.
"""
import json
import time

import sglang.benchmark.serving as serving

OUT = "/run/bench/request_times.jsonl"
_original = serving.ASYNC_REQUEST_FUNCS["sglang-oai"]
_times = []


async def _timed(request_func_input, pbar=None):
    out = await _original(request_func_input=request_func_input, pbar=pbar)
    _times.append([out.start_time, out.start_time + out.latency, time.perf_counter(), bool(out.success)])
    return out


serving.ASYNC_REQUEST_FUNCS["sglang-oai"] = _timed
try:
    serving.cli_main()
finally:
    with open(OUT, "w") as f:
        for row in _times:
            f.write(json.dumps(row) + "\n")
