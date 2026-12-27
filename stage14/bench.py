"""Built-in benchmark tools run as separate containers, on manifest slices, with every result checked.

- Slices: rows [start, start+n) of the manifest (e30a_manifest.py, sha256 checked), written in both tools' input
  formats to a fresh run directory (~/.cache/llmlab/stage14/runs/<label>/). Drivers preassign one slice per
  (rep, point) with layout(); everything paired at that (rep, point) — two engines, three tools, three CPU arms — and
  every retry of it sends the same prompts in the same order. A prompt therefore reaches one server more than once
  (E31's three tools, retries); prefix caching is off on both engines and every run asserts zero prefix-cache hit
  tokens (check_counters), so each repeat is computed again.
- Warm-ups are separate, unmeasured runs of the same client at the same concurrency (c requests from a warm-up region
  of the manifest) right before each measured run; the measured run itself has no warm-up, so its server counters
  must show exactly its n requests.
- vllm_bench(...): `vllm bench serve` from the pinned vLLM image plus pandas (stage14/bench.Dockerfile; the CPU image
  lacks the vllm[bench] extra the custom dataset needs), entrypoint overridden, custom dataset, raw /v1/completions,
  ignore_eos, temperature 0, fixed output length, no chat template, --disable-shuffle, ready check off
  (--ready-check-timeout-sec 0: otherwise it sends an extra, retried test request, serve.py:858), --num-warmups 0.
- sglang_bench(...): `python3 -m sglang.bench_serving` from the pinned SGLang image, backend sglang-oai
  (= /v1/completions), custom dataset in its conversation format, fixed output length, --warmup-requests 0. Its
  custom loader shuffles unconditionally (custom.py:92), so stage14/sglang_custom_noshuffle.py — the same file without
  the shuffle, also writing the order it loaded — is mounted read-only over it, after checking the image's file still
  has the sha256 the patch was made from. The loaded order must equal the slice. What is verified differs by client:
  vllm bench — dispatch order (its per-request start_times must be non-decreasing in slice order); SGLang's tool —
  the request set and its load order only (it records no send times; it creates its tasks in list order behind a
  FIFO semaphore, as vllm bench does, but that is not checked); the timer — workers take the next index under a lock.
- The client container: unique name llmlab-bench-<random>, labels llmlab.owner + llmlab.role=bench-client,
  --cidfile; removed and confirmed absent on every exit path (by id, or by its unique name when the id file is
  missing; only an explicit "no such container" counts as absent; a cleanup failure is raised). --network host (it
  reaches 127.0.0.1:18000), --cpuset-cpus CLIENT["cpus"], 4 GiB memory cap without swap, --cpu-shares 205, HF cache
  read-only and offline. The API key reaches the tool as OPENAI_API_KEY (vllm/benchmarks/lib/endpoint_request_func.py:152,
  sglang/benchmark/serving.py:131) from a 0600 --env-file removed after the run — never on a command line.
- check_*(result, prompts): completed = n, no failure or error, every input length 512 and output length 128 (from the
  server's usage), exactly 127 inter-token gaps per request (SGLang's tool: 1..127, since it drops empty-text chunks;
  the shortfall is recorded as merged_gaps), every TTFT > 0 and every gap >= 0 finite, duration > 0.
- stats(): TTFT / TPOT / ITL / E2E statistics recomputed here from the per-request arrays with one definition for every
  client (TPOT = sum of the 127 gaps / 127; ITL = all gaps; percentiles by linear interpolation, numpy's default); the
  tool's own numbers are kept as `native`, and our TTFT median must equal the tool's (a parse check).
- measure() / point(): one measured run with every check; any defect raises PointError. Only foreign CPU above the
  limit is "dirty" (retried by accepted(), up to 3 attempts, same slice).
"""
import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid

import engines
from engines import ACTIVE_CLIENT, KEYFILE, MODEL, SGL_IMAGE, SNAP, hold_lock

# docker build -f stage14/bench.Dockerfile -t llmlab/vllm-bench:0.27.1-pandas2.2.3 stage14 (2026-11-15)
BENCH_IMAGE = "sha256:f024838f18cdd3523dc8d9c5c8dfc815ce05d2f10ccecb6e5cf09099588d0e49"
HERE = os.path.dirname(os.path.abspath(__file__))
SGL_PATCH = os.path.join(HERE, "sglang_custom_noshuffle.py")
SGL_CUSTOM = "/opt/.venv/lib/python3.12/site-packages/sglang/benchmark/datasets/custom.py"
SGL_CUSTOM_SHA = "7f8460b6bfae2341d11270067620904f541315943ee94879d99cc227b4e2fc8e"
SGL_WRAP = os.path.join(HERE, "sglang_timestamps.py")   # records each request's client start/end

MANIFEST = os.path.expanduser("~/.cache/llmlab/stage14/manifest.jsonl")
MANIFEST_SHA = "ea09ed9e317a114731367d78a19bee9ca2a9cccab9514e009c4c46003d3cc82a"   # results/e30a_manifest.json
RUNS = os.path.expanduser("~/.cache/llmlab/stage14/runs")
HUB = os.path.expanduser("~/.cache/huggingface/hub")
IN_LEN, OUT_LEN = 512, 128
CLIENT_MEM = "4g"
CLIENT = {"cpus": "0-3"}   # E29 sets "16,17"
ATTEMPTS = 3
COOLDOWN_S = 60
_rows = None
_sgl_checked = False


class PointError(RuntimeError):
    """A measured point failed a validity check: the run stops (nothing about it is publishable)."""


def rows():
    global _rows
    if _rows is None:
        data = open(MANIFEST, "rb").read()
        if hashlib.sha256(data).hexdigest() != MANIFEST_SHA:
            raise RuntimeError(f"{MANIFEST} sha256 differs from {MANIFEST_SHA}; rebuild it with e30a_manifest.py")
        _rows = [json.loads(x) for x in data.decode().splitlines()]
    return _rows


def layout(base, end, reps, npoints, n):
    """Start row of the one slice for (rep 1.., point index 0..), shared by everything paired there and by its
    retries. Checks the range fits."""
    if base + reps * npoints * n > end:
        raise RuntimeError(f"slice layout needs rows {base}..{base + reps * npoints * n}, reserved {base}..{end}")
    return lambda rep, pi: base + ((rep - 1) * npoints + pi) * n


class Region:
    """Hands out disjoint warm-up slices from a reserved row range."""
    def __init__(self, lo, hi):
        self.pos, self.hi = lo, hi

    def take(self, n):
        if self.pos + n > self.hi:
            raise RuntimeError(f"out of warm-up rows ({self.pos}+{n} > {self.hi})")
        self.pos += n
        return self.pos - n


def slice_dir(label, start, n):
    r = rows()[start:start + n]
    if len(r) != n:
        raise RuntimeError(f"manifest has {len(rows())} rows; slice {start}+{n} does not fit")
    d = os.path.join(RUNS, label)
    if os.path.exists(d):
        raise RuntimeError(f"run directory {d} exists; labels must be unique")
    os.makedirs(d, mode=0o700)
    with open(os.path.join(d, "vllm.jsonl"), "w") as f:
        for x in r:
            f.write(json.dumps({"prompt": x["prompt"], "output_tokens": OUT_LEN}) + "\n")
    with open(os.path.join(d, "sglang.jsonl"), "w") as f:
        for x in r:   # SGLang's custom loader wants >= 2 turns; the 2nd is ignored with --sharegpt-output-len
            f.write(json.dumps({"conversations": [{"content": x["prompt"]}, {"content": "unused"}]}) + "\n")
    return d, [x["prompt"] for x in r]


def _key():
    hold_lock()
    return open(KEYFILE).read().strip()


def _absent(ref):
    """True only on an explicit 'no such container'; False if present; raises on any other inspect failure."""
    r = subprocess.run(["docker", "inspect", "--format", "{{.Id}}", ref], capture_output=True, text=True, timeout=30)
    if r.returncode == 0:
        return False
    # Docker's absence message for this very reference ("error: no such object: <ref>" on this host's docker CLI,
    # "Error: No such container: <ref>" on others); anything else is a failure
    if re.search(r"no such (object|container): " + re.escape(ref) + r"\s*$", r.stderr or "", re.M | re.I):
        return True
    raise RuntimeError(f"docker inspect {ref} failed: {r.stderr.strip()[-200:]}")


def _remove(ref):
    """Remove our client container (id or unique name); returns None or an error string. Never touches a container
    without our bench-client label."""
    try:
        if _absent(ref):
            return None   # already gone (--rm)
        r = subprocess.run(["docker", "inspect", "--format",
                            '{{index .Config.Labels "llmlab.role"}} {{index .Config.Labels "llmlab.owner"}}', ref],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0 or r.stdout.split() != ["bench-client", "llm-inference-lab"]:
            return f"container {ref} lacks our bench-client labels ({r.stdout.strip()!r}); not removed"
        rm = subprocess.run(["docker", "rm", "-f", ref], capture_output=True, text=True, timeout=60)
        if not _absent(ref):
            return f"client container {ref} still present after docker rm -f ({rm.stderr.strip()[-200:]})"
        return None
    except Exception as e:  # noqa: BLE001 - reported to the caller, which raises
        return f"cleanup of {ref} failed: {e!r}"


def _docker(image, entrypoint, args, run_dir, timeout, mounts=()):
    hold_lock()
    envf, cidf = os.path.join(run_dir, "key.env"), os.path.join(run_dir, "cid")
    fd = os.open(envf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"OPENAI_API_KEY={_key()}\n")
    name = f"llmlab-bench-{uuid.uuid4().hex[:12]}"
    cmd = ["docker", "run", "--rm", "--pull=never", "--name", name, "--cidfile", cidf, "--env-file", envf,
           "--label", "llmlab.owner=llm-inference-lab", "--label", "llmlab.role=bench-client",
           "--network", "host", "--cpuset-cpus", CLIENT["cpus"], "--cpu-shares", "205",
           "--memory", CLIENT_MEM, "--memory-swap", CLIENT_MEM,
           "-v", f"{HUB}:/hf/hub:ro", "-v", f"{run_dir}:/run/bench", "-e", "HF_HUB_OFFLINE=1", "-e", "HF_HOME=/hf",
           *[x for src, dst in mounts for x in ("-v", f"{src}:{dst}:ro")],
           "--entrypoint", entrypoint, image, *args]
    r = None
    ACTIVE_CLIENT["cidfile"] = cidf
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    finally:
        with engines.deferring():   # a signal here is recorded, then raised once the container is confirmed gone
            ACTIVE_CLIENT["cidfile"] = None
            err = None
            try:
                try:
                    cid = open(cidf).read().strip()
                except OSError:
                    cid = ""
            finally:
                try:
                    err = _remove(cid or name)   # removal first and unconditionally; the unique name is the fallback
                finally:
                    try:
                        os.unlink(envf)
                    except OSError as e:
                        err = (err + " | " if err else "") + f"could not delete {envf}: {e!r}"
        if err:
            raise RuntimeError(err)   # chained to the original exception, if any
    with open(os.path.join(run_dir, "tool.log"), "w") as f:
        f.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode != 0:
        raise PointError(f"{name} exited {r.returncode}: {r.stderr.strip()[-800:]}")
    return r


def vllm_bench(run_dir, n, c, timeout=3600):
    args = ["bench", "serve", "--backend", "openai", "--base-url", "http://127.0.0.1:18000",
            "--endpoint", "/v1/completions", "--model", MODEL, "--tokenizer", SNAP,
            "--dataset-name", "custom", "--dataset-path", "/run/bench/vllm.jsonl", "--skip-chat-template",
            "--disable-shuffle", "--custom-output-len", str(OUT_LEN), "--ignore-eos", "--temperature", "0",
            "--num-prompts", str(n), "--max-concurrency", str(c), "--request-rate", "inf",
            "--num-warmups", "0", "--ready-check-timeout-sec", "0",
            "--percentile-metrics", "ttft,tpot,itl,e2el",
            "--metric-percentiles", "50,95", "--save-result", "--save-detailed", "--result-dir", "/run/bench",
            "--result-filename", "result.json", "--disable-tqdm", "--seed", "0"]
    _docker(BENCH_IMAGE, "vllm", args, run_dir, timeout)
    return json.load(open(os.path.join(run_dir, "result.json")))


def _check_sgl_image():
    global _sgl_checked
    if not _sgl_checked:
        r = subprocess.run(["docker", "run", "--rm", "--pull=never", "--network", "none", "--entrypoint", "sha256sum",
                            SGL_IMAGE, SGL_CUSTOM], capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or r.stdout.split()[:1] != [SGL_CUSTOM_SHA]:
            raise RuntimeError(f"{SGL_CUSTOM} in the SGLang image is not the file the no-shuffle patch was made from: "
                               f"{r.stdout.strip()} {r.stderr.strip()[-200:]}")
        _sgl_checked = True


def sglang_bench(run_dir, n, c, timeout=3600):
    _check_sgl_image()
    args = ["/smls/sglang_timestamps.py", "--backend", "sglang-oai", "--base-url", "http://127.0.0.1:18000",
            "--model", MODEL, "--served-model-name", MODEL, "--tokenizer", SNAP,
            "--dataset-name", "custom", "--dataset-path", "/run/bench/sglang.jsonl",
            "--sharegpt-output-len", str(OUT_LEN), "--num-prompts", str(n), "--max-concurrency", str(c),
            "--request-rate", "inf", "--warmup-requests", "0", "--output-file", "/run/bench/result.jsonl",
            "--output-details", "--disable-tqdm", "--seed", "0", "--extra-request-body", '{"temperature": 0}']
    _docker(SGL_IMAGE, "python3", args, run_dir, timeout,
            mounts=[(SGL_PATCH, SGL_CUSTOM), (SGL_WRAP, "/smls/sglang_timestamps.py")])
    lines = open(os.path.join(run_dir, "result.jsonl")).read().splitlines()
    if len(lines) != 1:
        raise PointError(f"sglang result.jsonl has {len(lines)} lines, expected 1")
    res = json.loads(lines[0])
    res["_loaded_order"] = [json.loads(x) for x in open(os.path.join(run_dir, "loaded_order.jsonl")).read().splitlines()]
    res["_req_times"] = [json.loads(x) for x in open(os.path.join(run_dir, "request_times.jsonl")).read().splitlines()]
    return res


def _finite(x, lo):
    return type(x) in (int, float) and math.isfinite(x) and x >= lo   # type(): a JSON true/false is not a number


def _check_common(res, prompts, tool):
    n, p = len(prompts), []
    if res.get("completed") != n or res.get("failed", 0):
        p.append(f"completed={res.get('completed')} failed={res.get('failed')} of {n}")
    if len(res.get("errors") or []) != n or any(res["errors"]):
        p.append(f"errors: {[e for e in res.get('errors') or [] if e][:3]} ({len(res.get('errors') or [])} entries)")
    if res.get("input_lens") != [IN_LEN] * n:
        p.append(f"input lengths not all {IN_LEN}: {sorted(set(res.get('input_lens') or []))[:5]}")
    if res.get("output_lens") != [OUT_LEN] * n:
        p.append(f"output lengths not all {OUT_LEN}: {sorted(set(res.get('output_lens') or []))[:5]}")
    gaps = res.get("itls") or []
    if tool == "sglang":
        # SGLang's tool skips stream chunks whose text is empty (serving.py: `if data["choices"][0]["text"]:`).
        # vLLM sometimes streams a chunk with empty text (why is not established here), so two gaps arrive as one.
        # Fewer gaps are therefore accepted for this tool only, never more, and tool_stats() records the shortfall.
        if len(gaps) != n or not all(1 <= len(x) <= OUT_LEN - 1 for x in gaps):
            p.append(f"inter-token gap counts outside 1..{OUT_LEN - 1} ({len(gaps)} requests)")
        elif not all(_finite(g, 0) for x in gaps for g in x):
            p.append("an inter-token gap is negative or not finite")
    elif [len(x) for x in gaps] != [OUT_LEN - 1] * n:
        p.append(f"inter-token gap counts not all {OUT_LEN - 1} ({len(gaps)} requests)")
    elif not all(_finite(g, 0) for x in gaps for g in x):
        p.append("an inter-token gap is negative or not finite")
    ttfts = res.get("ttfts") or []
    if len(ttfts) != n or not all(_finite(t, 0) and t > 0 for t in ttfts):
        p.append("ttfts missing, not positive or not finite")
    if not (_finite(res.get("duration"), 0) and res["duration"] > 0):
        p.append(f"duration {res.get('duration')} is not a positive finite number")
    if "_loaded_order" in res and res["_loaded_order"] != prompts:
        p.append("SGLang's loader ordered the prompts differently from the slice")
    if tool == "sglang":
        rt = res.get("_req_times") or []
        if len(rt) != n or not all(_finite(a, 0) and _finite(b, 0) and b >= a and ok is True for a, b, _, ok in rt):
            p.append(f"SGLang tool request times missing or invalid ({len(rt)} of {n})")
    if tool == "vllm" and "start_times" not in res:
        p.append("vllm bench result lacks start_times (dispatch order and request envelope unverifiable)")
    if "start_times" in res:   # vllm bench records each request's send time: dispatch must follow the slice order
        st = res["start_times"]
        if len(st) != n or not all(_finite(x, 0) for x in st) or any(b < a for a, b in zip(st, st[1:])):
            p.append("vllm bench did not dispatch the requests in slice order (start_times not non-decreasing)")
    return p


def check_vllm(res, prompts):
    return _check_common(res, prompts, "vllm")


def check_sglang(res, prompts):
    return _check_common(res, prompts, "sglang")


def pct(xs, q):
    """Linear-interpolation percentile (numpy's default), q in [0, 100]."""
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


def stats(ttft_ms, tpot_ms, itl_ms, e2e_ms, duration):
    out = {}
    for name, xs in (("ttft", ttft_ms), ("tpot", tpot_ms), ("itl", itl_ms), ("e2el", e2e_ms)):
        out[f"mean_{name}_ms"] = sum(xs) / len(xs)
        out[f"median_{name}_ms"] = pct(xs, 50)
        out[f"p95_{name}_ms"] = pct(xs, 95)
    n = len(ttft_ms)
    out.update(duration=duration, completed=n, request_throughput=n / duration,
               output_throughput=n * OUT_LEN / duration)
    bad = [k for k, v in out.items() if not (type(v) in (int, float) and math.isfinite(v))]
    if bad:
        raise PointError(f"non-finite statistics {bad}")
    return out


def tool_stats(res):
    """(our stats, per-request ttft/tpot lists, problems) from a checked tool result. Duration (for throughput) is the
    client request envelope, first send to last token, for every tool: vllm bench from
    start_times + ttft + gaps, SGLang's tool from the per-request start/end times its wrapper records
    (sglang_timestamps.py). perf_counter is CLOCK_MONOTONIC, shared with the host monitor; the absolute envelope goes
    back to measure() as s["_envelope"], which checks it lies inside the docker call and judges foreign CPU over it.
    The gauge-derived window is kept only as a diagnostic: in E30 it missed up to 1.01 s of the requests."""
    ttft = [t * 1000 for t in res["ttfts"]]
    tpot = [sum(i) / (OUT_LEN - 1) * 1000 for i in res["itls"]]
    itl = [g * 1000 for i in res["itls"] for g in i]
    e2e = [t + sum(i) * 1000 for t, i in zip(ttft, res["itls"])]
    if "start_times" in res:
        es, ee = min(res["start_times"]), max(st + l / 1000 for st, l in zip(res["start_times"], e2e))
    else:
        es, ee = min(a for a, _, _, _ in res["_req_times"]), max(b for _, b, _, _ in res["_req_times"])
    s = stats(ttft, tpot, itl, e2e, ee - es)
    s["duration_source"] = "request envelope"
    s["_envelope"] = (es, ee)
    s["tool_duration"] = res["duration"]
    # For SGLang's tool these are text-event measurements (milestone review finding 2).
    # An empty interior token merges two gaps and keeps their summed time, so TPOT is unchanged.
    # An empty first token moves the first timestamp later: TTFT grows, TPOT shrinks, E2E (TTFT + gaps) is unchanged.
    # An empty last token drops the last interval: TPOT and E2E both come out short.
    # The tool's output cannot tell which case occurred; merged_gaps counts the shortfall in gaps, not its position.
    s["merged_gaps"] = sum(OUT_LEN - 1 - len(i) for i in res["itls"])
    s["requests_with_merged_gaps"] = sum(len(i) != OUT_LEN - 1 for i in res["itls"])
    s["native"] = {k: res.get(k) for k in ("median_ttft_ms", "median_tpot_ms", "p95_ttft_ms", "p95_tpot_ms",
                                           "output_throughput")}
    p = []
    if res.get("median_ttft_ms") is None or abs(s["median_ttft_ms"] - res["median_ttft_ms"]) > 1e-6 * max(1, s["median_ttft_ms"]):
        p.append(f"recomputed median TTFT {s['median_ttft_ms']} != tool's {res.get('median_ttft_ms')}")
    return s, ttft, tpot, p


def check_counters(c0, c1, n):
    """Server-side accounting, exact: the server finished exactly n requests in this window, 512 prompt and 128
    generated tokens each, no prefix-cache hit tokens, no preemption (vLLM) / retraction (SGLang)."""
    d = {k: c1[k] - c0[k] for k in c0}
    p = []
    if d["requests"] != n:
        p.append(f"server finished {d['requests']} requests, expected {n}")
    if d["prompt"] != IN_LEN * n:
        p.append(f"server prompt tokens {d['prompt']}, expected {IN_LEN * n}")
    if d["gen"] != OUT_LEN * n:
        p.append(f"server generated {d['gen']} tokens, expected {OUT_LEN * n}")
    if d["cache_hit_tokens"] != 0:
        p.append(f"prefix-cache hit tokens {d['cache_hit_tokens']} (caching must be off)")
    if d["preemptions"] != 0:
        p.append(f"preemptions or retractions {d['preemptions']}")
    return d, p


def settled(e, what, timeout=20.0):
    """Counters once they have stopped moving with the server idle: two reads 1 s apart that are equal, running and
    waiting both 0 (SGLang updates some counters after the response returns, e.g. its own start-up warm-up request)."""
    import engines
    end, prev = time.monotonic() + timeout, None
    while time.monotonic() < end:
        cur = e.counters()
        if cur == prev and engines.load(e) == (0.0, 0.0):
            return cur
        prev = cur
        time.sleep(1.0)
    raise PointError(f"{e.name} counters still moving or server busy {timeout:.0f} s {what}")


def _tool_run(tool, n, c):
    def run(d, prompts):
        res = (vllm_bench if tool == "vllm" else sglang_bench)(d, n, c)
        p = _check_common(res, prompts, tool)
        if p:
            return {}, [], [], p
        return tool_stats(res)
    return run


def measure(e, srv, label, start, n, c, run, tool, watch=None, foreign_max=0.6):
    """Shared frame of one measured run: slice, settled counters, monitor, the run itself (`run(dir, prompts)` returns
    (stats, ttft list, tpot list, problems)), settled counters, all checks over the active window. Raises PointError on
    any defect."""
    import monitor
    d, prompts = slice_dir(label, start, n)
    c0 = settled(e, f"before {label}")
    with monitor.Monitor(e, srv["container_id"], srv.get("cpuset") or "0-31", watch=watch,
                         client_cpus=CLIENT["cpus"]) as m:
        t0 = time.monotonic()
        summ, ttft, tpot, p = run(d, prompts)
        t1 = time.monotonic()
    c1 = settled(e, f"after {label}")
    delta, pc = check_counters(c0, c1, n)
    env = summ.pop("_envelope", None)
    if not p and (env is None or not (t0 <= env[0] <= env[1] <= t1)):
        # the client clock must be the host's CLOCK_MONOTONIC: the envelope has to lie inside the docker call
        p.append(f"client request envelope {env} is not inside the call [{t0:.3f}, {t1:.3f}] (clock mismatch?)")
    mon = m.summary(t0, t1, envelope=env if not p else None)
    m.dump(os.path.join(d, "monitor.json.gz"))
    pm, dirty = monitor.validate(mon, c, foreign_max)
    problems = p + pc + pm
    if problems:
        raise PointError(f"{label}: " + " | ".join(problems))
    return {"label": label, "tool": tool, "c": c, "n": n, "slice": [start, start + n], "summary": summ,
            "server_delta": delta, "cpu_stat_delta": mon.get("cpu_stat_delta"), "monitor": mon, "dirty": dirty,
            "ttft_ms": [round(x, 3) for x in ttft], "tpot_ms": [round(x, 4) for x in tpot]}


def warm_up(e, label, start, c, tool):
    """c requests of this client's kind at concurrency c, unmeasured; its results and server counters are still
    checked (a failed warm-up stops the run)."""
    d, prompts = slice_dir(label, start, c)
    c0 = settled(e, f"before {label}")
    _, _, _, p = _tool_run(tool, c, c)(d, prompts)
    _, pc = check_counters(c0, settled(e, f"after {label}"), c)
    if p + pc:
        raise PointError(f"{label}: " + " | ".join(p + pc))


def point(e, srv, label, start, n, c, warm_start, tool="vllm", watch=None, foreign_max=0.6):
    """Warm-up (c requests from warm_start) then the measured run of n requests at concurrency c."""
    warm_up(e, f"{label}-warm", warm_start, c, tool)
    return measure(e, srv, label, start, n, c, _tool_run(tool, n, c), tool, watch, foreign_max)


QUIET = {"hold_s": 60, "max_wait_s": 3600, "limit": 0.4}


def wait_quiet(server_cid, server_watch, client_watch):
    """Quiescence precondition before every measured attempt (code reviews 2-6; E29's first run, 2026-11-15, lost arm B
    to another project's benchmark load): wait until, over QUIET["hold_s"] consecutive seconds, both the server domain
    (server CPUs + siblings, minus the idle server's own cgroup usage) and the client domain (client CPUs + siblings,
    minus this process and its children) carry <= QUIET["limit"] CPU of other work. Up to QUIET["max_wait_s"]; then it
    proceeds and the attempt's own foreign-CPU check decides. Returns the seconds waited (recorded per run). Yields to
    other projects while they are busy instead of measuring through them."""
    import monitor
    t_begin = time.monotonic()
    sv, cl = monitor.siblings(monitor.parse_cpus(server_watch)), monitor.siblings(monitor.parse_cpus(client_watch))
    while True:
        a_st, a_cg, a_me, t_a = monitor._stat(), engines.cgroup_cpu_usec(server_cid), monitor._self_usec(), time.monotonic()
        time.sleep(QUIET["hold_s"])
        b_st, b_cg, b_me, t_b = monitor._stat(), engines.cgroup_cpu_usec(server_cid), monitor._self_usec(), time.monotonic()
        w = t_b - t_a
        f_srv = (sum(b_st[c][0] - a_st[c][0] for c in sv) / monitor.HZ - (b_cg - a_cg) / 1e6) / w
        f_cli = (sum(b_st[c][0] - a_st[c][0] for c in cl) / monitor.HZ - (b_me - a_me) / 1e6) / w
        if (f_srv <= QUIET["limit"] and f_cli <= QUIET["limit"]) or t_b - t_begin >= QUIET["max_wait_s"]:
            return {"waited_s": round(t_b - t_begin, 1), "server_foreign": round(f_srv, 3),
                    "client_foreign": round(f_cli, 3), "quiet": f_srv <= QUIET["limit"] and f_cli <= QUIET["limit"]}


def accepted(label, start, attempt_fn, out_rejected, quiet=None):
    """Up to ATTEMPTS tries of attempt_fn(label, start) on the same slice, each after wait_quiet(*quiet) when given; a try
    is repeated only when its window was dirty (foreign CPU). Returns the clean record, or None when every try was dirty (the driver records that as a
    problem: the run then exits non-zero)."""
    for attempt in range(1, ATTEMPTS + 1):
        if attempt > 1:
            time.sleep(COOLDOWN_S)   # the retry starts from a rested server, not straight after a full run
        q = wait_quiet(*quiet) if quiet else None
        r = attempt_fn(f"{label}-a{attempt}", start)
        r["attempt"], r["quiet_wait"] = attempt, q
        if not r["dirty"]:
            return r
        out_rejected.append({k: v for k, v in r.items() if k not in ("summary", "ttft_ms", "tpot_ms")})
    return None
