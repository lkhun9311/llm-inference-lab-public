"""An independent timer for the same requests the built-in tools send (design-reconcile.md finding 6).

Closed loop: `c` worker threads take the next prompt from the slice, each sending a streaming /v1/completions request
(max_tokens 128, ignore_eos, temperature 0, stream_options.include_usage) through stage13/client.py's connection,
which enforces a total deadline per request. One run deadline covers the whole run: a request's own deadline is never
later than it, workers take no new prompt after it, and run() does not return while any worker is alive (it raises).

Token events (code review 1 finding 7; revised after E31 run 3): an SSE event with `choices` counts as one token,
as in vllm bench, also when its text is empty — vLLM streams such token events (cause not established), and skipping
them merged two gaps. An empty choice that carries a finish_reason is counted as the last token only when the server's
completion_tokens is one more than the other token events; otherwise it is a tokenless end marker (milestone review
finding 1). Empty token events are counted per request (empty_events, terminal_empty_token). The request body
is vllm bench's, field for field (code reviews 4-5), so token boundaries are checked by count on both engines: 128
events = 128 completion tokens. Dispatch: workers take the next index under a lock and send after releasing it, so
two concurrent sends can swap — the request set is fixed, the exact arrival order is not.
  TTFT = t_first - t_send; TPOT = (t_last - t_first) / (completion_tokens - 1); E2E = t_last - t_send;
  ITL = every gap between consecutive token events (127 per request)
(vLLM bench's definitions: vllm/benchmarks/serve.py:607-611, lib/endpoint_request_func.py:233-257).
A request is accepted only with completion_tokens = 128, prompt_tokens = 512 and 128 token events.
"""
import json
import threading
import time

from engines import MODEL
from client import _Call  # noqa: PLC2701 - the stage 13 connection with its total deadline


def one(prompt, timeout):
    # exactly vllm bench's completions body (vllm/benchmarks/lib/endpoint_request_func.py:175-186 + _update_payload_common
    # with --ignore-eos and --temperature 0), so timer vs vllm bench differ only in the client
    body = {"model": MODEL, "prompt": prompt, "repetition_penalty": 1.0, "max_tokens": 128, "logprobs": None,
            "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True, "temperature": 0.0}
    t_send = time.perf_counter(); t_first = t_last = None; n = 0; usage = None; buf = b""; gaps = []; empty = 0
    pending_end = None; terminal_empty = False
    with _Call("POST", "/v1/completions", body, timeout) as c:
        if c.resp.status != 200:
            raise RuntimeError(f"HTTP {c.resp.status}: {b''.join(c.chunks())[:200]!r}")
        for b in c.chunks():
            buf += b
            *lines, buf = buf.split(b"\n")
            for line in lines:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    # vLLM sometimes streams a token event with empty text (cause not established here).
                    # Like vllm bench, every choice event counts as one token event; empty ones are only counted.
                    now = time.perf_counter()
                    if not ch.get("text"):
                        if ch.get("finish_reason") is not None:
                            # An empty final event is either the last token or a tokenless end marker.
                            # Which one is decided after the usage count arrives (milestone review finding 1).
                            pending_end = now
                            continue
                        empty += 1
                    if t_last is not None:
                        gaps.append(now - t_last)
                    t_first = t_first or now
                    t_last = now
                    n += 1
    if usage is None:
        raise RuntimeError(f"no usage chunk ({n} token events)")
    k = usage.get("completion_tokens")
    if pending_end is not None and k == n + 1:
        # The server counted one more token than the text-bearing events: the empty final event was that token.
        if t_last is not None:
            gaps.append(pending_end - t_last)
        t_first = t_first or pending_end
        t_last = pending_end
        n += 1
        empty += 1
        terminal_empty = True
    if t_first is None:
        raise RuntimeError(f"no token events ({n})")
    return {"ttft": t_first - t_send, "tpot": (t_last - t_first) / (k - 1), "e2e": t_last - t_send,
            "events": n, "completion_tokens": k, "prompt_tokens": usage.get("prompt_tokens"), "t_send": t_send,
            "empty_events": empty, "terminal_empty_token": terminal_empty, "gaps": gaps,
            "t_end": t_last}


def run(prompts, c, deadline_s):
    """Returns (results in prompt order, problems, wall seconds). Raises if a worker outlives the run deadline."""
    out, problems, lock, nxt = [None] * len(prompts), [], threading.Lock(), [0]
    t0 = time.perf_counter()
    end = t0 + deadline_s

    def worker():
        while True:
            with lock:
                i = nxt[0]; nxt[0] += 1
            left = end - time.perf_counter()
            if i >= len(prompts):
                return
            if left <= 1:
                with lock:
                    problems.append(f"request {i}: not sent, run deadline reached")
                continue
            try:
                r = one(prompts[i], left)
                # An event that is not JSON raises inside one() and is reported below.
                # A missing or extra token event fails this count check.
                if (r["completion_tokens"], r["prompt_tokens"], r["events"]) != (128, 512, 128):
                    with lock:
                        problems.append(f"request {i}: tokens/prompt/events {r['completion_tokens']}/"
                                        f"{r['prompt_tokens']}/{r['events']}")
                out[i] = r
            except Exception as e:  # noqa: BLE001 - every failure is a problem, never a dropped sample
                with lock:
                    problems.append(f"request {i}: {e!r}")

    th = [threading.Thread(target=worker, daemon=True) for _ in range(c)]
    for t in th:
        t.start()
    for t in th:
        t.join(max(0.0, end + 30 - time.perf_counter()))
    if any(t.is_alive() for t in th):
        raise RuntimeError("loadgen workers still alive 30 s after the run deadline")
    return out, problems, time.perf_counter() - t0
