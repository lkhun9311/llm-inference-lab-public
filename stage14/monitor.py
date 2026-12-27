"""Background record of one benchmark point (design-reconcile.md findings 8-9, code reviews 1-3).

- 4 Hz: the engine's running / waiting request gauges (and SGLang's retracted gauge) from /metrics, with timestamps.
- 2 Hz: /proc/stat jiffies for the watched CPUs, the server container's cgroup usage_usec and cpu.stat (throttling),
  /proc/pressure/cpu, scaling_cur_freq of the server CPUs, the k10temp Tctl temperature, and — when the client may run
  on watched CPUs — the client container's and this process's CPU time.

summary() judges foreign CPU, server CPU and throttling over the CLIENT REQUEST ENVELOPE (first send to last token, in
the host's CLOCK_MONOTONIC, passed in by bench.measure), bracketed by host samples, so client start-up, dataset loading
and exit do not dilute them and no request time is left out. The gauge-derived active
window is kept for the gauge checks (coverage, achieved concurrency) and as a diagnostic. dump() writes every raw
sample so any figure can be recomputed later.

foreign CPU = busy time on the watched CPUs (the server CPUs and their SMT siblings, or E29's wider set) minus the
server cgroup's own usage, per second of wall time: the share of those CPUs that something other than the server
used. When the benchmark's own client (label llmlab.role=bench-client) and this driver process may run on watched CPUs
(E29's quota arms), their CPU time is subtracted too: the client container's cgroup usage (cumulative from its
creation) and this process's utime+stime (all threads).

validate(): the acceptance rule for one point. Retraction is checked from SGLang's cumulative counter
(engines.SGLang.counters, bench.check_counters); the 4 Hz gauge is an extra check.
"""
import gzip
import json
import math
import os
import re
import subprocess
import threading
import time

from engines import ACTIVE_CLIENT, cgroup_cpu_stat, cgroup_cpu_usec, get, metric

HZ = os.sysconf("SC_CLK_TCK")


def parse_cpus(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def siblings(cpus):
    out = set(cpus)
    for c in cpus:
        with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
            out |= set(parse_cpus(f.read().strip()))
    return sorted(out)


def _stat():
    """{cpu: (busy_jiffies, total_jiffies)} from /proc/stat."""
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            m = re.match(r"cpu(\d+) (.*)", line)
            if m:
                v = [int(x) for x in m.group(2).split()]
                idle = v[3] + v[4]          # idle + iowait
                total = sum(v[:8])          # user..steal (guest is already inside user)
                out[int(m.group(1))] = (total - idle, total)
    return out


def _psi():
    with open("/proc/pressure/cpu") as f:
        return int(re.search(r"^some .* total=(\d+)$", f.read(), re.M).group(1))


def _tctl():
    for h in os.listdir("/sys/class/hwmon"):
        d = f"/sys/class/hwmon/{h}"
        try:
            if open(f"{d}/name").read().strip() == "k10temp":
                return int(open(f"{d}/temp1_input").read()) / 1000
        except OSError:
            continue
    return None


def _mhz(cpus):
    out = []
    for c in cpus:
        try:
            out.append(int(open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read()) / 1000)
        except OSError:
            return None
    return out


def _client_usec():
    """Cumulative CPU usec of the running bench-client container, found through the --cidfile bench._docker() is
    writing (engines.ACTIVE_CLIENT) — a file read, not a `docker ps` (whose dockerd work would itself land in
    foreign CPU). None when no client container runs."""
    path = ACTIVE_CLIENT.get("cidfile")
    try:
        cid = open(path).read().strip() if path else ""
        return cgroup_cpu_usec(cid) if cid else None
    except OSError:
        return None   # not created yet, or already exited


def _self_usec():
    with open("/proc/self/stat") as f:
        v = f.read().rsplit(")", 1)[1].split()
    # utime + stime of all threads, plus cutime + cstime of reaped children (the docker CLI processes)
    return (int(v[11]) + int(v[12]) + int(v[13]) + int(v[14])) / HZ * 1e6


class Monitor:
    def __init__(self, engine, container_id, server_cpus, watch=None, client_cpus=None):
        """watch: CPUs to account (default: server CPUs + siblings). client_cpus: where the client container and this
        process are pinned; their usage is subtracted when those CPUs are watched."""
        self.engine, self.cid = engine, container_id
        self.cpus = parse_cpus(server_cpus)
        self.watch = siblings(parse_cpus(watch)) if watch else siblings(self.cpus)
        self.sub_client = bool(client_cpus) and bool(set(parse_cpus(client_cpus)) & set(self.watch))
        # the client's own domain (its CPUs + SMT siblings), accounted separately when it does not overlap the server's
        self.cwatch = [] if (not client_cpus or self.sub_client) else siblings(parse_cpus(client_cpus))
        self.all_cpus = sorted(set(self.watch) | set(self.cwatch))
        self.client_usec = 0.0
        self.gauges, self.host, self.errors = [], [], []
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._gauge_loop, daemon=True),
                         threading.Thread(target=self._host_loop, daemon=True)]

    def _gauge_loop(self):
        names = [self.engine.RUNNING, self.engine.WAITING] + (["sglang:num_retracted_reqs"]
                                                               if self.engine.name == "sglang" else [])
        while not self._stop.is_set():
            t = time.monotonic()
            try:
                text = get("/metrics", timeout=5)
                vals = [metric(text, n) for n in names]
                if None in vals:
                    self.errors.append(f"gauge missing at {t:.1f}: {dict(zip(names, vals))}")
                else:
                    self.gauges.append((t, *vals))
            except Exception as e:  # noqa: BLE001 - recorded; the point is rejected if samples are missing
                self.errors.append(f"gauge read failed at {t:.1f}: {e!r}")
            self._stop.wait(max(0.0, 0.25 - (time.monotonic() - t)))

    def _host_loop(self):
        while not self._stop.is_set():
            t = time.monotonic()
            try:
                st = _stat()
                cu = _client_usec()
                if cu is not None:
                    self.client_usec = max(self.client_usec, cu)
                self.host.append({"t": t, "busy": {c: st[c][0] for c in self.all_cpus},
                                  "client_usec": self.client_usec, "self_usec": _self_usec(),
                                  "total": {c: st[c][1] for c in self.all_cpus},
                                  "cg_usec": cgroup_cpu_usec(self.cid), "cpu_stat": cgroup_cpu_stat(self.cid),
                                  "psi_us": _psi(),
                                  "mhz": _mhz(self.cpus), "tctl": _tctl()})
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"host read failed at {t:.1f}: {e!r}")
            self._stop.wait(max(0.0, 0.5 - (time.monotonic() - t)))

    def __enter__(self):
        for th in self._threads:
            th.start()
        # return only once a host sample and, after it, an idle gauge sample exist: activity starts after this, so the
        # last idle gauge sample before it (the window start) is preceded by a host sample (the bracket summary() needs)
        end = time.monotonic() + 10

        def ready():
            return self.host and any(x[0] > self.host[0]["t"] and x[1] + x[2] == 0 for x in self.gauges)
        while not ready() and time.monotonic() < end and not self.errors:
            time.sleep(0.05)
        if not ready():
            self.__exit__()
            raise RuntimeError(f"monitor produced no first sample in 10 s: {self.errors[:3]}")
        return self

    def __exit__(self, *a):
        # keep sampling until one gauge sample and then one host sample fall after the caller's end
        # (the gauge-derived window is a diagnostic: it does not bound the client's requests, see summary())
        # (the server's gauges can lag the last response briefly, so wait for an idle sample, then a host sample)
        t_end, deadline = time.monotonic(), time.monotonic() + 10
        while time.monotonic() < deadline and not self.errors:
            idle = [x[0] for x in self.gauges if x[0] > t_end and x[1] + x[2] == 0]
            if idle and self.host and self.host[-1]["t"] > idle[0]:
                break
            time.sleep(0.05)
        self._stop.set()
        for th in self._threads:
            th.join(timeout=10)
            if th.is_alive():
                self.errors.append("monitor thread did not stop")

    def dump(self, path):
        """Every raw gauge and host sample (gzip JSON), so acceptance can be recomputed without re-running."""
        with gzip.open(path, "wt") as f:
            json.dump({"watch": self.watch, "cwatch": self.cwatch, "cpus": self.cpus, "sub_client": self.sub_client,
                       "hz": HZ, "gauges": self.gauges, "host": self.host, "errors": self.errors}, f)

    def summary(self, t0, t1, envelope=None):
        """Statistics over the ACTIVE window inside [t0, t1] (code review 3: the tool's own start-up, dataset loading
        and exit are idle time and must not dilute the numbers). Active = running + waiting > 0. The window runs from
        the last idle gauge sample before the first active one to the first idle sample after the last active one, so
        it was meant to contain the whole measured phase. It does not: exported gauges can lag request transitions, and
        in E30 client request envelopes exceeded this window by up to 1.01 s (milestone review finding 3).
        Host figures (foreign CPU, server CPU, cgroup throttling) use the host samples bracketing the client request
        envelope (0.5 s apart), not this window."""
        out = {"errors": self.errors[:20], "n_errors": len(self.errors), "call_s": t1 - t0}
        g = [x for x in self.gauges if t0 - 0.5 <= x[0] <= t1 + 10.0]   # __exit__ samples past t1
        act = [k for k, x in enumerate(g) if x[1] + x[2] > 0]
        if not act or act[0] == 0 or act[-1] == len(g) - 1:
            out["window_error"] = (f"no idle sample before/after the active phase "
                                   f"({len(g)} samples, active {act[:1]}..{act[-1:]})")
            return out
        g = g[act[0] - 1:act[-1] + 2]
        ws, we = g[0][0], g[-1][0]
        gaps = [b[0] - a[0] for a, b in zip(g, g[1:])]

        def integral(i):
            return sum((b[0] - a[0]) * a[i] for a, b in zip(g, g[1:])) / (we - ws)
        out.update(window_s=we - ws, gauge_samples=len(g), gauge_max_gap_s=max(gaps),
                   achieved_running_mean=integral(1), waiting_mean=integral(2),
                   running_max=max(x[1] for x in g), waiting_max=max(x[2] for x in g))
        if len(g[0]) > 3:
            out["retracted_max"] = max(x[3] for x in g)
        if envelope is None:
            out["window_error"] = "no client request envelope to judge host figures over"
            return out
        es, ee = envelope
        out.update(envelope_s=ee - es, gauge_window_start_minus_envelope_s=ws - es,
                   envelope_end_minus_gauge_window_s=ee - we)
        before = [x for x in self.host if x["t"] <= es]
        after = [x for x in self.host if x["t"] >= ee]
        if not before or not after:
            out["window_error"] = "no host sample bracketing the client request envelope"
            return out
        a, b = before[-1], after[0]
        hs = [x["t"] for x in self.host if a["t"] <= x["t"] <= b["t"]]
        out.update(host_samples=len(hs), host_max_gap_s=max(y - x for x, y in zip(hs, hs[1:])),
                   host_overhang_s=max(es - a["t"], b["t"] - ee))
        wall = b["t"] - a["t"]
        busy = sum(b["busy"][c] - a["busy"][c] for c in self.watch) / HZ
        own = (b["cg_usec"] - a["cg_usec"]) / 1e6
        ours = (b["client_usec"] - a["client_usec"] + b["self_usec"] - a["self_usec"]) / 1e6
        if self.cwatch:
            cbusy = sum(b["busy"][c] - a["busy"][c] for c in self.cwatch) / HZ
            out.update(client_watched_cpus=self.cwatch, client_busy_cpu=cbusy / wall,
                       client_own_cpu=ours / wall, client_foreign_cpu=(cbusy - ours) / wall)
            ours_in_server = 0.0
        else:
            ours_in_server = ours
        out.update(host_window_s=wall, watched_cpus=self.watch, busy_cpu=busy / wall, server_cpu=own / wall,
                   client_and_driver_cpu_subtracted=ours / wall if self.sub_client else None,
                   foreign_cpu=(busy - own - ours_in_server) / wall,
                   sibling_busy_cpu=sum(b["busy"][c] - a["busy"][c] for c in self.watch if c not in self.cpus)
                   / HZ / wall,
                   psi_some_frac=(b["psi_us"] - a["psi_us"]) / 1e6 / wall,
                   cpu_stat_delta={k: b["cpu_stat"][k] - a["cpu_stat"][k] for k in b["cpu_stat"]
                                   if k in a["cpu_stat"]})
        h = [x for x in self.host if a["t"] <= x["t"] <= b["t"]]
        mhz = [m for x in h if x["mhz"] for m in x["mhz"]]
        temps = [x["tctl"] for x in h if x["tctl"] is not None]
        out.update(mhz_mean=sum(mhz) / len(mhz) if mhz else None, mhz_min=min(mhz) if mhz else None,
                   tctl_max=max(temps) if temps else None)
        return out


CLIENT_FOREIGN_MAX = 0.6   # CPU-seconds per second of foreign work on the client's CPUs + siblings (see bench.py)


def validate(mon, c, foreign_max):
    """Problems that make a point unpublishable. Gauge checks use the gauge window, host checks the client envelope
    (summary()): the gauge window was found; >= 3 gauge
    samples per second and no gap > 1 s; the running gauge reached c (every point has c <= the engine's 32 seats);
    foreign CPU finite and >= -0.1 (else the accounting is broken). Returns (problems, dirty): dirty = foreign CPU
    above foreign_max (retried, not a defect). SGLang retraction is checked from its counter (bench.check_counters)."""
    p = []
    if mon.get("n_errors"):
        p.append(f"monitor errors: {mon.get('errors')}")
    if mon.get("window_error"):
        return p + [mon["window_error"]], False
    win = mon["window_s"]
    if mon["gauge_samples"] < max(4, 3 * win) or mon["gauge_max_gap_s"] > 1.0:
        p.append(f"monitor coverage {mon['gauge_samples']} gauge samples over {win:.1f} s (need >= 3 Hz), max gap "
                 f"{mon['gauge_max_gap_s']:.2f} s (need <= 1 s)")
    if mon["running_max"] != c:
        p.append(f"running gauge max {mon['running_max']} != concurrency {c}")
    if mon.get("retracted_max"):
        p.append(f"SGLang retracted requests (gauge max {mon['retracted_max']})")
    if mon["host_max_gap_s"] > 1.0 or mon["host_overhang_s"] > 1.0:
        p.append(f"host samples too sparse: max gap {mon['host_max_gap_s']:.2f} s, bracket overhang "
                 f"{mon['host_overhang_s']:.2f} s (each must be <= 1 s)")
    f = mon["foreign_cpu"]
    if not math.isfinite(f) or f < -0.1:
        p.append(f"foreign CPU {f} is impossible (< -0.1 or not finite): the CPU accounting is broken")
    cf = mon.get("client_foreign_cpu")
    if cf is not None and (not math.isfinite(cf) or cf < -0.1):
        p.append(f"client-side foreign CPU {cf} is impossible: the CPU accounting is broken")
    return p, f > foreign_max or (cf is not None and cf > CLIENT_FOREIGN_MAX)
