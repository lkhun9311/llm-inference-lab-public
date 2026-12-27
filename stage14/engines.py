"""The two stage 14 servers behind one interface: start/stop under the client lock, identity checks, metrics.

vLLM uses stage13/serve.sh (container llmlab-vllm) and stage13/labsrv.identify; SGLang uses stage14/sglang.sh (container
llmlab-sglang). Both publish 127.0.0.1:18000 and keep their API key in ~/.cache/llmlab/api-key, so stage13/client.py
reaches whichever one is up; the scripts refuse to start one while the other exists.

Every number a driver publishes is tied to a checked server: identify() asserts the image digest, label, cpuset (no
quota), memory cap, the exact command line, the pinned model revision, that the API key is enforced (401 without it
and with a wrong one), and returns the effective configuration read back from the server.
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stage13"))
import labsrv  # noqa: E402  (refuses DOCKER_HOST, forces DOCKER_CONTEXT=default)
from client import KEYFILE, MODEL, get, hold_lock, metric, post, status_with_key  # noqa: E402

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
ACTIVE_CLIENT = {"cidfile": None}   # set by bench._docker() while a client container runs (read by monitor.py)
SNAP = f"/hf/hub/models--{MODEL.replace('/', '--')}/snapshots/{REVISION}"
SGL_SCRIPT = os.path.join(HERE, "sglang.sh")
_sg = open(SGL_SCRIPT).read()
SGL_IMAGE = re.search(r"^IMAGE=(\S+)", _sg, re.M).group(1)
VLLM_IMAGE = labsrv.IMAGE


def _run(script, *a, timeout=330):
    """A lifecycle script in its own process group under the exclusive client lock (passed as LLMLAB_LOCK_FD)."""
    fd = hold_lock()
    p = subprocess.Popen(["bash", script, *a], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True, pass_fds=(fd,), env={**os.environ, "LLMLAB_LOCK_FD": str(fd)})
    try:
        so, se = p.communicate(timeout=timeout)
    except BaseException:   # timeout, interrupt: the script and its docker children go too
        os.killpg(p.pid, 9)
        p.communicate(timeout=30)
        raise
    if p.returncode != 0:
        raise RuntimeError(f"{os.path.basename(script)} {' '.join(a[:2])} exited {p.returncode}: {se.strip()[-600:]}")
    return se


def _inspect(name):
    r = subprocess.run(["docker", "inspect", name], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"docker inspect {name} failed: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout)[0]


def _absent(name):
    r = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^{name}$"], capture_output=True, text=True, timeout=30)
    return r.returncode == 0 and not r.stdout.strip()


def _key_enforced():
    probe = {"model": MODEL, "prompt": "hi", "max_tokens": 1}
    for key, method, path, body in ((None, "GET", "/v1/models", None),
                                    (None, "POST", "/v1/completions", probe),
                                    ("wrong-" + os.urandom(8).hex(), "POST", "/v1/completions", probe)):
        if (st := status_with_key(key, method, path, body)) != 401:
            raise RuntimeError(f"{method} {path} with key={'none' if key is None else 'wrong'} got HTTP {st}, "
                               f"expected 401: the API key is not enforced")


def cgroup_cpu_usec(container_id):
    """usage_usec of the container's cgroup (systemd driver, cgroup v2)."""
    p = f"/sys/fs/cgroup/system.slice/docker-{container_id}.scope/cpu.stat"
    with open(p) as f:
        return int(re.search(r"^usage_usec (\d+)$", f.read(), re.M).group(1))


class VLLM:
    name, container, image = "vllm", labsrv.NAME, VLLM_IMAGE
    RUNNING, WAITING = "vllm:num_requests_running", "vllm:num_requests_waiting"

    FIXED = ["--no-enable-prefix-caching", "--max-num-seqs", "32"]   # every stage 14 run (code review 1 finding 4)

    def __init__(self, cpuset="8-15", mem="8G", kv=2, env=None, quota=None, omp_cpus=None, reserved=None):
        """cpuset: --cpuset (always given in stage 14: no server may run on every CPU); quota: --cpus N in addition
        (E29 arms A and C). omp_cpus: the OpenMP thread list the server log must report (identify() fails otherwise)."""
        if not cpuset:
            raise ValueError("stage 14 servers always get a cpuset")
        self.cpuset, self.mem, self.kv, self.env, self.quota, self.extra = (
            cpuset, mem, kv, dict(env or {}), quota, list(self.FIXED))
        self.omp_cpus, self.reserved = omp_cpus, reserved

    def start(self):
        a = ["start", MODEL, "--mem", self.mem, "--kv", str(self.kv)]
        a += ["--cpuset", self.cpuset] + (["--cpus", str(self.quota)] if self.quota else [])
        for k, v in self.env.items():
            a += ["--env", f"{k}={v}"]
        return _run(labsrv.SERVE, *a, "--", *self.extra)

    def stop(self):
        return labsrv.stop()

    def identify(self):
        srv = labsrv.identify(self.mem, self.quota, self.extra, cpuset=self.cpuset, env=self.env, revision=REVISION)
        _key_enforced()
        c = _inspect(self.container)
        srv["container_id"] = c["Id"]
        srv["cpu_weight"] = check_weight(c)
        srv["cache_config"] = labsrv.cache_info()
        log = subprocess.run(["docker", "logs", self.container], capture_output=True, text=True, timeout=30)
        text = log.stdout + log.stderr
        m = re.search(r"local_rank=0, core ids=\[([0-9, ]*)\]", text)
        r = re.search(r"reserved_cpus=\[([0-9, ]*)\]", text)
        if not m:
            raise RuntimeError("vLLM log has no OpenMP 'core ids' line; the thread binding is unknown")
        srv["omp_cpus"] = [int(x) for x in m.group(1).split(",") if x.strip()]
        srv["reserved_cpus"] = [int(x) for x in r.group(1).split(",") if x.strip()] if r else None
        nd = re.search(r"non-default args: (\{.*\})", text)
        if not nd or "'max_num_seqs': 32" not in nd.group(1) or "'enable_prefix_caching': False" not in nd.group(1):
            raise RuntimeError("vLLM non-default args do not show max_num_seqs 32 and prefix caching off")
        if srv["cache_config"].get("enable_prefix_caching") != "False":
            raise RuntimeError(f"vLLM cache_config enable_prefix_caching={srv['cache_config'].get('enable_prefix_caching')}")
        if self.omp_cpus is not None and srv["omp_cpus"] != self.omp_cpus:
            raise RuntimeError(f"vLLM OMP threads on {srv['omp_cpus']}, expected {self.omp_cpus}")
        if self.reserved is not None and srv["reserved_cpus"] != self.reserved:   # a missing log line fails too
            raise RuntimeError(f"vLLM reserved CPUs {srv['reserved_cpus']}, expected {self.reserved}")
        srv["engine"] = "vllm"
        return srv

    def counters(self):
        t = get("/metrics")
        out = {"prompt": metric(t, "vllm:prompt_tokens_total"), "gen": metric(t, "vllm:generation_tokens_total"),
               "requests": metric(t, "vllm:request_success_total"),
               "cache_hit_tokens": metric(t, "vllm:prefix_cache_hits_total"),
               "preemptions": metric(t, "vllm:num_preemptions_total")}
        missing = [k for k, v in out.items() if v is None]
        if missing:
            raise RuntimeError(f"vLLM /metrics lacks {missing}")
        return out


class SGLang:
    name, container, image = "sglang", "llmlab-sglang", SGL_IMAGE
    RUNNING, WAITING = "sglang:num_running_reqs", "sglang:num_queue_reqs"

    # fixed for every stage 14 run (code review 1 finding 4): no radix cache, 32 seats like vLLM's --max-num-seqs 32,
    # and an explicit KV pool. SGLang profiles its pool from the cgroup limit minus what it sees in use at start
    # (utils/common.py:911-927 + kv_cache_configurator.py), and the profile moved between starts (preflight 106,503,
    # E30 run 2 76,610 tokens), so the pool is pinned below both: 65,536 tokens. The sweep needs at most
    # 32 x (512 + 128) = 20,480; vLLM's 2 GiB budget gives 174,720 — neither binds (no preemption/retraction is checked)
    FIXED = ["--disable-radix-cache", "--max-running-requests", "32", "--max-total-tokens", "65536"]

    def __init__(self, cpuset="8-15", mem="8G"):
        self.cpuset, self.mem, self.extra = cpuset, mem, list(self.FIXED)

    def start(self):
        return _run(SGL_SCRIPT, "start", MODEL, "--cpuset", self.cpuset, "--mem", self.mem, "--", *self.extra)

    def stop(self):
        try:
            _run(SGL_SCRIPT, "stop")
            return None if _absent(self.container) else f"{self.container} still present after stop"
        except Exception as e:  # noqa: BLE001 - reported, never raised over the body's error
            return f"sglang.sh stop raised {e!r}"

    def identify(self):
        hold_lock()
        c = _inspect(self.container)
        if (c["Config"].get("Labels") or {}).get(labsrv.LABEL_K) != labsrv.LABEL_V:
            raise RuntimeError(f"{self.container} lacks the owner label")
        if c["Config"]["Image"] != self.image or not c["State"]["Running"]:
            raise RuntimeError(f"{self.container} image {c['Config']['Image']} running={c['State']['Running']}")
        pb = (c["HostConfig"].get("PortBindings") or {}).get("30000/tcp") or []
        if [(p.get("HostIp"), p.get("HostPort")) for p in pb] != [("127.0.0.1", "18000")]:
            raise RuntimeError(f"{self.container} port bindings {pb}")
        hc = c["HostConfig"]
        weight = check_weight(c)
        want_mem = int(self.mem.rstrip("G")) * 1024 ** 3
        got = (hc.get("Memory"), hc.get("MemorySwap"), hc.get("NanoCpus") or 0, hc.get("CpusetCpus") or "")
        if got != (want_mem, want_mem, 0, self.cpuset):
            raise RuntimeError(f"{self.container} limits {got}")
        key = open(KEYFILE).read().strip()
        want = ["python3", "-m", "sglang.launch_server", "--model-path", SNAP, "--served-model-name", MODEL,
                "--device", "cpu", "--dtype", "bfloat16", "--tp", "1", "--disable-overlap-schedule",
                "--enable-metrics", "--host", "0.0.0.0", "--port", "30000", "--api-key", key, *self.extra]
        if [c["Path"], *c["Args"]] != want:
            raise RuntimeError(f"{self.container} command differs from sglang.sh's: "
                               f"{[a if a != key else '<key>' for a in [c['Path'], *c['Args']]]}")
        _key_enforced()
        # SGLang exports its request gauges and token counters only after it has served a request; one 1-token
        # completion makes them exist before any driver reads a baseline (counters are only ever used as deltas)
        # Its own start-up warm-up request (6 prompt / 8 generated tokens in the preflight) is counted only once a
        # later request is served (smoke test 2026-11-15: it appeared in the next run's delta), so two requests go
        # out and identify() waits until the counters show all three before any baseline is taken.
        for _ in range(2):
            post("/v1/completions", {"model": MODEL, "prompt": "hi", "max_tokens": 1, "temperature": 0})
        end = time.monotonic() + 20
        while (metric(get("/metrics"), "sglang:num_requests_total") or 0) < 3:
            if time.monotonic() > end:
                raise RuntimeError(f"SGLang counted {metric(get('/metrics'), 'sglang:num_requests_total')} requests "
                                   f"after its warm-up + 2, expected 3")
            time.sleep(0.5)
        served = json.loads(get("/v1/models"))["data"]
        if [m.get("id") for m in served] != [MODEL]:
            raise RuntimeError(f"/v1/models ids {[m.get('id') for m in served]}")
        info = None
        for path in ("/server_info", "/get_server_info"):
            try:
                info = json.loads(get(path))
                break
            except Exception:  # noqa: BLE001 - try the older route name
                continue
        if info is None:
            raise RuntimeError("SGLang server_info unavailable; the effective configuration is unknown")
        if info.get("model_path") != SNAP:
            raise RuntimeError(f"SGLang model_path {info.get('model_path')} != {SNAP}")
        log = subprocess.run(["docker", "logs", self.container], capture_output=True, text=True, timeout=30)
        m = re.search(r"local_omp_cpuid=([0-9,]+)", log.stdout + log.stderr)
        if not m:
            raise RuntimeError("SGLang log has no local_omp_cpuid line; the thread binding is unknown")
        from monitor import parse_cpus
        omp = [int(x) for x in m.group(1).split(",")]
        want = {"disable_radix_cache": True, "max_running_requests": 32, "max_total_tokens": 65536,
                "dtype": "bfloat16", "device": "cpu", "tp_size": 1, "stream_interval": 1,
                "disable_overlap_schedule": True}
        bad = {k: info.get(k) for k, v in want.items() if info.get(k) != v}
        if bad or omp != parse_cpus(self.cpuset):
            raise RuntimeError(f"SGLang effective config {bad} / OMP CPUs {omp} differ from {want} / {self.cpuset}")
        pool = metric(get("/metrics"), "sglang:max_total_num_tokens")
        if pool != 65536:
            raise RuntimeError(f"SGLang KV pool sglang:max_total_num_tokens={pool}, expected 65536")
        keep = ("disable_radix_cache", "max_running_requests", "chunked_prefill_size", "max_prefill_tokens",
                "max_total_tokens", "dtype", "device", "tp_size", "stream_interval", "schedule_policy",
                "disable_overlap_schedule", "attention_backend", "sampling_backend", "page_size")
        return {"engine": "sglang", "image": self.image, "revision": REVISION, "container_id": c["Id"],
                "cpu_weight": weight,
                "mem": self.mem, "cpuset": self.cpuset, "args": self.extra,
                "omp_cpus": omp,
                "server_info": {k: info.get(k) for k in keep},
                "max_total_num_tokens": pool}

    def counters(self):
        t = get("/metrics")
        prompt_sum = metric(t, "sglang:prompt_tokens_histogram_sum")
        uncached_sum = metric(t, "sglang:uncached_prompt_tokens_histogram_sum")
        out = {"prompt": metric(t, "sglang:prompt_tokens_total"), "gen": metric(t, "sglang:generation_tokens_total"),
               "requests": metric(t, "sglang:num_requests_total"),
               "cache_hit_tokens": None if prompt_sum is None or uncached_sum is None else prompt_sum - uncached_sum,
               # cumulative retraction counter (sglang/srt/observability/metrics_collector.py:557, incremented at
               # scheduler.py:4503). A labelled counter has no sample until its first increment (multiprocess
               # export: preflight metrics.txt has none), so absent = no retraction since the server started
               "preemptions": metric(t, "sglang:num_retracted_requests_total") or 0.0}
        missing = [k for k, v in out.items() if v is None]
        if missing:
            raise RuntimeError(f"SGLang /metrics lacks {missing}")
        return out


def load(engine):
    t = get("/metrics")
    run, wait = metric(t, engine.RUNNING), metric(t, engine.WAITING)
    if run is None or wait is None:
        raise RuntimeError(f"{engine.RUNNING}/{engine.WAITING} missing from /metrics")
    return run, wait


def assert_idle(engine, what):
    lw = load(engine)
    if lw != (0.0, 0.0):
        raise RuntimeError(f"{engine.name} not idle {what}: running,waiting={lw}")


def cgroup_cpu_stat(container_id):
    """The container cgroup's cpu.stat as a dict (usage_usec, nr_periods, nr_throttled, throttled_usec, ...)."""
    with open(f"/sys/fs/cgroup/system.slice/docker-{container_id}.scope/cpu.stat") as f:
        return {k: int(v) for k, v in (line.split() for line in f if line.strip())}


def pin_self(cpus):
    """Pin this process (and the threads / docker CLI children it starts later) to the client CPUs."""
    from monitor import parse_cpus
    os.sched_setaffinity(0, set(parse_cpus(cpus)))
    return sorted(os.sched_getaffinity(0))


class Terminated(BaseException):
    """SIGTERM / SIGHUP turned into an exception in the main thread, so the drivers' cleanup path runs."""


DEFERRED = []


class deferring:
    """Context manager: SIGTERM / SIGHUP / SIGINT are recorded, not raised, inside the block (container cleanup must
    finish); on leaving, the previous handlers come back and a recorded signal is raised as Terminated."""
    def __enter__(self):
        import signal
        self.prev = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        self.got = []
        for sig in self.prev:
            signal.signal(sig, lambda signum, frame: self.got.append(signum))
        return self

    def __exit__(self, et, ev, tb):
        import signal
        for sig, h in self.prev.items():
            signal.signal(sig, h)
        DEFERRED.extend(self.got)
        # outside the final cleanup a deferred signal still ends the run (as Terminated) once the block is done;
        # inside it (_FINAL) it is only recorded, and engines.finish() exits non-zero
        if self.got and et is None and not _FINAL[0]:
            raise Terminated(f"signals {self.got} during container cleanup")
        return False


_FINAL = [False]


def finish(out, exc, stop_err, problems):
    """Called after the servers are confirmed stopped: the default signal actions come back first (a signal from here on
    terminates the process, non-zero), then any signal deferred earlier becomes a problem, then labsrv.finish prints
    the JSON and exits non-zero on any problem."""
    import signal
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if DEFERRED:
        problems = list(problems) + [f"signals {DEFERRED} were deferred during cleanup"]
    labsrv.finish(out, exc, stop_err, problems)


def on_signals():
    """While a driver works, SIGTERM / SIGHUP raise Terminated (the cleanup path runs)."""
    import signal

    def handler(signum, frame):
        raise Terminated(f"signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, handler)


def defer_signals():
    """During final cleanup, SIGTERM / SIGHUP / SIGINT are recorded, not raised, so stopping the servers cannot be cut
    short; engines.finish() then exits non-zero if any arrived."""
    import signal
    _FINAL[0] = True

    def handler(signum, frame):
        DEFERRED.append(signum)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, handler)


def check_weight(c):
    """The low CPU weight is part of identity: HostConfig.CpuShares 205 and the cgroup's effective cpu.weight below the
    default 100 (on this host shares 205 become cpu.weight 29: smoke test 2026-11-15)."""
    if c["HostConfig"].get("CpuShares") != 205:
        raise RuntimeError(f"{c['Name']} CpuShares {c['HostConfig'].get('CpuShares')}, expected 205")
    with open(f"/sys/fs/cgroup/system.slice/docker-{c['Id']}.scope/cpu.weight") as f:
        w = int(f.read())
    if not 1 <= w < 100:
        raise RuntimeError(f"{c['Name']} cgroup cpu.weight {w}, expected a low weight (< 100)")
    return w
