"""E28: prefix caching — a long shared prefix, with and without vLLM's prefix cache.

A ~1,600-token system prompt (the same for every request) plus a different short question per request; 6 requests in
sequence, streamed, up to 16 new tokens each (the server's completion_tokens is recorded); time to first content
chunk per request, measured at the client (includes HTTP, tokenisation, queueing and SSE parsing — not the engine's
own TTFT). Three servers in the order on, off, on (restarted via serve.sh, mem 8G, kv 2 GiB, 8 cpus): default and
--no-enable-prefix-caching; repeating "on" shows coarse drift from order/host state (one off arm: a disturbance only
in the middle would not be told apart — a demonstration, not a controlled benchmark).
Each arm is checked, not assumed: the server is ours with exactly the arm's arguments (labsrv.identify("8G", 8, ...)),
and exclusive (enforced per-start API key read only under client.py's exclusive client lock; idle before and after);
/metrics vllm:cache_config_info reports enable_prefix_caching as expected; both prefix-cache counters exist; and the
measured requests' hit delta equals the expected value: 0 for the off arm, and for the on arm the sum over requests
of the longest prefix each shares with any earlier prompt on that server (warm-ups included), floored to whole
blocks of the server's block size. Prompt ids are built with the tokenizer of the container's own snapshot and
checked against the server's prompt_tokens; every request must report usage (completion_tokens).
Before the measured requests each server gets 2 warm-up requests with a different system prompt of a similar length
(their shared prefix with the measured prompts is computed and must be below one block): the first-request cost of a
fresh server (about 40 s in the first run) is paid there. Whether that covers every one-time cost for the measured
length is not verified; warm-up TTFTs are recorded so it can be seen.
Exit status: non-zero if an arm failed to start or a check failed, if the body raised, or if the final stop failed.
Memory budget: run under a 10G memory cap, the whole run (this driver, small, plus the server). The
vLLM server it starts is a separate docker workload with its own hard limit 8G (serve.sh: --memory = --memory-swap,
admission check MemAvailable >= limit + 4 GiB, one container at a time — the previous one is stopped first).
Run: MEM=10G run stage13/e28_prefix_caching.py > results/e28_prefix_caching.json
"""
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labsrv  # noqa: E402
from client import MODEL, get, metric, stream_chat  # noqa: E402  (get/metric: counters)

SYSTEM = ("You are a careful assistant for a team that studies LLM inference engines. "
          "Background notes follow. ") + " ".join(
    f"Note {i}: the KV cache stores keys and values per layer; paged blocks avoid reserving the maximum length; "
    f"prefill fills the cache and decode extends it one token at a time." for i in range(40))
WARM = ("You are a terse reviewer of database storage engines. Reference material follows. ") + " ".join(
    f"Item {i}: a B-tree page splits when full; a log-structured merge tree batches writes into sorted runs; "
    f"compaction rewrites runs to bound read amplification." for i in range(40))
QUESTIONS = ["What does prefill do?", "Why are blocks paged?", "Name one cost of decode.",
             "What is stored per layer?", "Summarise the notes in five words.", "Which step is one token at a time?"]
SNAPS = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/")
ARMS = (("prefix_caching_on", [], True), ("prefix_caching_off", ["--", "--no-enable-prefix-caching"], False),
        ("prefix_caching_on_again", [], True))


def counters():
    t = get("/metrics")
    c = {"queries": metric(t, "vllm:prefix_cache_queries_total"), "hits": metric(t, "vllm:prefix_cache_hits_total")}
    if None in c.values():
        raise RuntimeError(f"prefix-cache counters missing from /metrics: {c}")
    return c


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def ask(system, q):
    text, ttft, total, chunks, usage = stream_chat([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                                   temperature=0, max_tokens=16)
    if ttft is None:
        raise RuntimeError(f"no content chunk for {q!r}")
    if not usage or usage.get("completion_tokens") is None or usage.get("prompt_tokens") is None:
        raise RuntimeError(f"no usage for {q!r}: {usage}")
    return {"ttft_ms": round(ttft * 1e3, 1), "total_ms": round(total * 1e3, 1), "chunks": chunks,
            "completion_tokens": usage["completion_tokens"], "prompt_tokens": usage["prompt_tokens"]}


def arm(extra, want_on):
    err = labsrv.stop()
    if err:
        raise RuntimeError(err)
    r = labsrv.sh("start", MODEL, "--mem", "8G", "--kv", "2", "--cpus", "8", *extra)
    if r.returncode != 0:
        raise RuntimeError("start failed: " + r.stderr.strip()[-1200:])
    srv = labsrv.identify("8G", 8, extra[1:])
    ci = labsrv.cache_info()
    flag, block = ci.get("enable_prefix_caching"), int(ci["block_size"])
    if flag != str(want_on):
        raise RuntimeError(f"enable_prefix_caching={flag}, expected {want_on}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAPS + srv["revision"])
    ids = lambda system, q: tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                                     add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
    warm_q = ("Say hello.", "Say goodbye.")
    seen = [ids(WARM, q) for q in warm_q]
    meas = [ids(SYSTEM, q) for q in QUESTIONS]
    warm_share = max(common(w, m) for w in seen for m in meas)
    if warm_share >= block:
        raise RuntimeError(f"warm-up shares {warm_share} tokens (>= one {block}-token block) with the measured prompts")
    expected = 0
    for m in meas:
        expected += max(common(m, p) for p in seen) // block * block if want_on else 0
        seen.append(m)
    labsrv.assert_idle("before the warm-up")
    warm = [ask(WARM, q)["ttft_ms"] for q in warm_q]
    before = counters()
    rows = []
    for q, m in zip(QUESTIONS, meas):
        rows.append(ask(SYSTEM, q))
        if rows[-1]["prompt_tokens"] != len(m):
            raise RuntimeError(f"server prompt_tokens {rows[-1]['prompt_tokens']} != local {len(m)} for {q!r}")
        time.sleep(0.5)
    after = counters()
    labsrv.assert_idle("after the measured requests")
    hits, queries = after["hits"] - before["hits"], after["queries"] - before["queries"]
    res = {"revision": srv["revision"], "enable_prefix_caching": flag, "block_size": block, "warmup_ttft_ms": warm,
           "warmup_shared_tokens": warm_share, "per_request": rows, "first_ttft_ms": rows[0]["ttft_ms"],
           "median_ttft_ms_rest": statistics.median(x["ttft_ms"] for x in rows[1:]),
           "hit_tokens": hits, "expected_hit_tokens": expected, "queried_tokens": queries,
           "prompt_tokens_sum": sum(len(m) for m in meas)}
    if hits != expected:
        raise RuntimeError(f"hit delta {hits} != expected {expected} (result: {res})")
    return res


out = {"experiment": "E28 prefix caching", "system_prompt_chars": len(SYSTEM), "warmup_prompt_chars": len(WARM),
       "requests": len(QUESTIONS), "ttft": "client-observed, first non-empty content chunk"}
problems, exc = [], None
try:
    for label, extra, want_on in ARMS:
        try:
            out[label] = arm(extra, want_on)
        except Exception as e:  # noqa: BLE001 - recorded per arm, and fails the run below
            labsrv.trace(e)
            out[label] = {"error": repr(e)[-1500:]}
            problems.append(f"{label}: {e!r}"[:300])
except BaseException as e:  # noqa: BLE001 - e.g. KeyboardInterrupt: still stop and report
    exc = labsrv.trace(e)
labsrv.finish(out, exc, labsrv.stop(), problems)
