"""Tiny OpenAI-compatible client for the stage 13 vLLM server (stdlib only).

Exclusive use: before the first request a process takes an exclusive, non-blocking flock on
~/.cache/llmlab/client.lock and keeps it until it exits; only then does it read the per-start API key serve.sh wrote
(~/.cache/llmlab/api-key). A second stage 13 client process refuses to run instead of sharing the server, and vLLM
refuses /v1 requests without the key (labsrv.identify checks that a keyless request gets 401). Together: while a
driver runs, the requests on the server are its own.
Total deadline: every call gets `timeout` seconds for everything — connect, status line and headers, body. A watchdog
timer shuts the socket down at the deadline, which makes any blocked read return, and the call raises Deadline.
"""
import fcntl
import http.client
import json
import os
import re
import socket
import threading
import time

HOST, PORT = "127.0.0.1", 18000
BASE = f"http://{HOST}:{PORT}"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
KEYDIR = os.path.expanduser("~/.cache/llmlab")
KEYFILE = os.path.join(KEYDIR, "api-key")
_lock_fd = None


class Deadline(TimeoutError):
    pass


def hold_lock():
    """Take (once per process) the exclusive client lock; raises if another stage 13 client holds it."""
    global _lock_fd
    if _lock_fd is None:
        os.makedirs(KEYDIR, mode=0o700, exist_ok=True)
        fd = os.open(os.path.join(KEYDIR, "client.lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RuntimeError("another stage 13 client process holds ~/.cache/llmlab/client.lock; not sharing the server")
        _lock_fd = fd
    return _lock_fd


def _headers(auth=True):
    h = {"Content-Type": "application/json"}
    if auth:
        hold_lock()
        if os.path.exists(KEYFILE):
            h["Authorization"] = "Bearer " + open(KEYFILE).read().strip()
    return h


class _Call:
    """One HTTP request under a total deadline. Use as a context manager; .resp is the http.client response."""

    def __init__(self, method, path, body, timeout, auth=True, key=None):
        self.deadline = time.monotonic() + timeout
        self.fired = False
        self.sock = None          # the connected socket, kept even after http.client detaches it (Connection: close)
        # socket timeout = the whole budget: a fresh server can take ~40 s before its first byte; the watchdog below
        # is what enforces the total deadline
        self.conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
        self.timer = threading.Timer(timeout, self._fire)
        self.timer.daemon = True
        h = _headers(auth)
        if not auth and key is not None:
            h["Authorization"] = "Bearer " + key
        self.args = (method, path, None if body is None else json.dumps(body).encode(), h)

    def _fire(self):
        self.fired = True
        for s in (self.sock, self.conn.sock):
            try:
                if s is not None:
                    s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def __enter__(self):
        self.timer.start()
        try:
            self.conn.connect()
            self.sock = self.conn.sock
            if self.fired:            # the deadline passed during connect
                raise Deadline("total deadline exceeded (connect)")
            self.conn.request(*self.args[:3], headers=self.args[3])
            self.resp = self.conn.getresponse()
        except Exception as e:
            self.__exit__(None, None, None)
            if isinstance(e, Deadline):
                raise
            if self.fired:
                raise Deadline("total deadline exceeded (connect/headers)") from e
            raise
        return self

    def chunks(self):
        while True:
            try:
                b = self.resp.read1(65536) if self.resp.fp is not None else b""
            except Exception as e:
                if self.fired:
                    raise Deadline("total deadline exceeded (body)") from e
                raise
            if self.fired:
                raise Deadline("total deadline exceeded (body)")
            if not b:
                return
            yield b

    def body(self):
        data = b"".join(self.chunks())
        if self.resp.status >= 400:
            raise RuntimeError(f"HTTP {self.resp.status}: {data[:300]!r}")
        return data

    def __exit__(self, *a):
        self.timer.cancel()
        self.conn.close()


def post(path, body, timeout=120):
    with _Call("POST", path, body, timeout) as c:
        return json.loads(c.body())


def get(path, timeout=30):
    with _Call("GET", path, None, timeout) as c:
        return c.body().decode()


def status_with_key(key, method="GET", path="/v1/models", body=None, timeout=30):
    """HTTP status of a request sent with `key` instead of the real API key (None: no Authorization header).
    labsrv uses it to check the key is enforced."""
    with _Call(method, path, body, timeout, auth=False, key=key) as c:
        b"".join(c.chunks())
        return c.resp.status


def stream_chat(messages, timeout=120, **params):
    """Streams a chat completion. Returns (text, ttft_s, total_s, n_chunks, usage).
    ttft_s is client-observed: from before the request to the first non-empty content chunk (None if none came);
    usage is the server's final usage chunk (stream_options.include_usage), e.g. completion_tokens."""
    body = {"model": MODEL, "messages": messages, "stream": True, "stream_options": {"include_usage": True}, **params}
    t0 = time.perf_counter(); ttft = None; parts = []; chunks = 0; usage = None
    buf = b""
    with _Call("POST", "/v1/chat/completions", body, timeout) as c:
        if c.resp.status >= 400:
            raise RuntimeError(f"HTTP {c.resp.status}: {b''.join(c.chunks())[:300]!r}")
        for b in c.chunks():
            buf += b
            *lines, buf = buf.split(b"\n")
            for line in lines:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                usage = ev.get("usage") or usage
                if not ev.get("choices"):
                    continue
                delta = ev["choices"][0]["delta"].get("content")
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(delta); chunks += 1
    return "".join(parts), ttft, time.perf_counter() - t0, chunks, usage


def metric(text, name, label=None):
    """Sum of a Prometheus sample family in /metrics text (all label sets), or one label's value with label=."""
    total = None
    for m in re.finditer(rf"^{re.escape(name)}(\{{[^}}]*\}})? (\S+)$", text, re.M):
        if label is not None:
            lm = re.search(rf'{re.escape(label)}="([^"]*)"', m.group(1) or "")
            return lm.group(1) if lm else None
        total = (total or 0.0) + float(m.group(2))
    return total
