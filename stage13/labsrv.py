"""Shared checks for the stage 13 drivers: which container is serving, cleanup that reports, fail-closed exits.

- identify(mem, cpus, extra): the container llmlab-vllm must carry serve.sh's owner label, run serve.sh's pinned
  image digest, be running, publish 8000/tcp on 127.0.0.1:18000 (the port client.py talks to), have exactly the
  memory/swap/CPU limits given, exactly serve.sh's vLLM arguments (--served-model-name MODEL --dtype bfloat16) plus
  `extra` and nothing else, and the API key in client.py's key file; /v1/models must name the same snapshot path the
  container was started with. Returns the revision and KV budget taken from the container itself.
- load() / assert_idle(): running and waiting request counts from /metrics. With the API key enforced (checked) and
  client.py's exclusive client lock held by this process, only this process can submit requests, so (0, 0) means
  nothing is in flight.
- cache_info(): vLLM's CacheConfig as exported in /metrics (vllm:cache_config_info labels).
- sh(): serve.sh under the exclusive client lock (taken before any stop/start, passed to serve.sh).
- stop(): serve.sh stop; returns None or an error string (non-zero exit, timeout, anything raised) — never raises.
- finish(): prints the JSON, then exits non-zero if the body raised, the stop failed, or a check failed.
"""
import json
import os
import re
import subprocess
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from client import KEYFILE, MODEL, get, hold_lock, metric, status_with_key  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.join(HERE, "serve.sh")
NAME = "llmlab-vllm"
_src = open(SERVE).read()
# local daemon only, the same rule serve.sh enforces: no DOCKER_HOST, and the default context (not a selected remote one)
if os.environ.get("DOCKER_HOST"):
    raise RuntimeError("DOCKER_HOST is set; stage 13 must use the local docker daemon")
os.environ["DOCKER_CONTEXT"] = "default"
IMAGE = re.search(r"^IMAGE=(\S+)", _src, re.M).group(1)
LABEL_K, LABEL_V = re.search(r"^LABEL=([^=\s]+)=(\S+)", _src, re.M).groups()


def sh(*a, timeout=330):
    """serve.sh in its own process group; on timeout the whole group (bash and its docker children) is killed.
    The exclusive client lock is taken first (before any stop/start), and its locked descriptor is handed to
    serve.sh (LLMLAB_LOCK_FD), which refuses to touch the server without it."""
    fd = hold_lock()
    p = subprocess.Popen(["bash", SERVE, *a], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True, pass_fds=(fd,), env={**os.environ, "LLMLAB_LOCK_FD": str(fd)})
    try:
        so, se = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        so, se = p.communicate(timeout=30)
        raise subprocess.TimeoutExpired(p.args, timeout, so, se)
    return subprocess.CompletedProcess(p.args, p.returncode, so, se)


def identify(mem, cpus, extra=(), cpuset=None, env=None, revision=None):
    """cpus: the --cpus quota (None = none); cpuset: the --cpuset list (None = none); at least one is given.
    env: the serve.sh --env pairs expected ({} or None = none of them set); revision: required model revision."""
    if cpus is None and cpuset is None:
        raise ValueError("give cpus, cpuset or both")
    hold_lock()   # before any read of the API key (also the comparison below)
    r = subprocess.run(["docker", "inspect", NAME], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"docker inspect {NAME} failed: {r.stderr.strip()[-300:]}")
    c = json.loads(r.stdout)[0]
    if (c["Config"].get("Labels") or {}).get(LABEL_K) != LABEL_V:
        raise RuntimeError(f"{NAME} lacks label {LABEL_K}={LABEL_V}; not ours")
    if c["Config"]["Image"] != IMAGE:
        raise RuntimeError(f"{NAME} runs {c['Config']['Image']}, expected {IMAGE}")
    if not c["State"]["Running"]:
        raise RuntimeError(f"{NAME} is not running")
    pb = (c["HostConfig"].get("PortBindings") or {}).get("8000/tcp") or []
    if [(p.get("HostIp"), p.get("HostPort")) for p in pb] != [("127.0.0.1", "18000")]:
        raise RuntimeError(f"{NAME} port bindings {pb} are not 127.0.0.1:18000")
    hc = c["HostConfig"]
    want_mem = int(mem.rstrip("G")) * 1024 ** 3
    want = (want_mem, want_mem, int(cpus * 1e9) if cpus else 0, cpuset or "")
    got = (hc.get("Memory"), hc.get("MemorySwap"), hc.get("NanoCpus") or 0, hc.get("CpusetCpus") or "")
    if got != want:
        raise RuntimeError(f"{NAME} limits mem/swap/nanocpus/cpuset {got}, expected {want}")
    want_args = ["--served-model-name", MODEL, "--dtype", "bfloat16", *extra]
    ep, cmd = c["Config"].get("Entrypoint") or [], c["Config"].get("Cmd") or []
    if ep != ["vllm", "serve"] or [c["Path"], *c["Args"]] != [*ep, *cmd]:
        raise RuntimeError(f"{NAME} runs {c['Path']} {c['Args']}, expected entrypoint vllm serve + its command")
    if cmd[1:] != want_args:
        raise RuntimeError(f"{NAME} vLLM args {cmd[1:]} != {want_args}")
    want_env, env = env, dict(e.split("=", 1) for e in c["Config"]["Env"])
    env_k = {k: env[k] for k in ("VLLM_CPU_OMP_THREADS_BIND", "VLLM_CPU_NUM_OF_RESERVED_CPU") if k in env}
    if env_k != (want_env or {}):
        raise RuntimeError(f"{NAME} CPU env {env_k} != expected {want_env or {}}")
    if not os.path.exists(KEYFILE) or env.get("VLLM_API_KEY") != open(KEYFILE).read().strip():
        raise RuntimeError(f"{NAME} API key missing or not the one in {KEYFILE}")
    probe = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    for key, method, path, body in ((None, "GET", "/v1/models", None),
                                    (None, "POST", "/v1/chat/completions", probe),
                                    ("wrong-" + os.urandom(8).hex(), "POST", "/v1/chat/completions", probe)):
        if (st := status_with_key(key, method, path, body)) != 401:
            raise RuntimeError(f"{method} {path} with key={'none' if key is None else 'wrong'} got HTTP {st}, "
                               f"expected 401: the API key is not enforced")
    snap = cmd[0]
    served = json.loads(get("/v1/models"))["data"]
    if [m.get("root") for m in served] != [snap]:
        raise RuntimeError(f"/v1/models roots {[m.get('root') for m in served]} != container snapshot {snap}")
    m = re.fullmatch(r"/hf/hub/models--[^/]+/snapshots/([0-9a-f]{40})", snap)
    if not m:
        raise RuntimeError(f"unexpected snapshot path {snap}")
    if revision is not None and m.group(1) != revision:
        raise RuntimeError(f"{NAME} serves revision {m.group(1)}, expected {revision}")
    return {"image": IMAGE, "revision": m.group(1), "snapshot_in_container": snap,
            "kv_gib": float(env["VLLM_CPU_KVCACHE_SPACE"]), "args": cmd[1:], "mem": mem, "cpus": cpus,
            "cpuset": cpuset, "cpu_env": env_k}


def load():
    t = get("/metrics")
    run, wait = metric(t, "vllm:num_requests_running"), metric(t, "vllm:num_requests_waiting")
    if run is None or wait is None:
        raise RuntimeError("num_requests_running/waiting missing from /metrics")
    return run, wait


def assert_idle(what):
    lw = load()
    if lw != (0.0, 0.0):
        raise RuntimeError(f"server not idle {what}: running,waiting={lw}")


def cache_info():
    text = get("/metrics")
    m = re.search(r"^vllm:cache_config_info\{([^}]*)\}", text, re.M)
    if not m:
        raise RuntimeError("vllm:cache_config_info missing from /metrics")
    return dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))


def stop():
    try:
        r = sh("stop")
        if r.returncode != 0:
            return f"serve.sh stop exited {r.returncode}: {r.stderr.strip()[-300:]}"
        left = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^{NAME}$"], capture_output=True, text=True,
                              timeout=30)
        if left.returncode != 0 or left.stdout.strip():
            return f"{NAME} still present after stop: {left.stdout.strip()} {left.stderr.strip()[-200:]}"
        return None
    except Exception as e:  # noqa: BLE001 - a cleanup failure must be reported, not raised over the body's error
        return f"serve.sh stop raised {e!r}"


def finish(out, exc=None, stop_err=None, problems=()):
    print(json.dumps(out, indent=1, ensure_ascii=False))
    msgs = list(problems)
    if exc is not None:
        msgs.append(f"run raised {exc!r} (traceback above)")
    if stop_err:
        msgs.append(stop_err + " — check `docker ps`")
    if msgs:
        sys.exit("FAILED: " + " | ".join(msgs))


def trace(e):
    traceback.print_exception(e)
    return e
