"""E26: sampling parameters through the API — is a seeded request reproducible, alone and alongside other requests?

Stage 3 E16 F showed a shared random stream makes a request's token depend on its batch position. vLLM takes a
per-request `seed`. Here (temperature 1.0, top_p 0.9, 40 new tokens, prompt fixed), comparing vLLM's generated token
ids (return_token_ids), not decoded text:
  A  seed=1234 asked 3 times alone                    -> identical?
  B  seed=1234 asked while 7 other requests are running (3 rounds) -> identical to A?
  C  no seed, asked 3 times alone                      -> how many distinct outputs?
  D  temperature 0 vs top_k=1 (temperature 1)          -> same ids?
  E  greedy (no randomness at all) alone vs while 7 others run -> same ids?
  F  greedy with top-5 logprobs alone (twice, as a control) vs while 7 others run: did the chosen token's
     log-probability move, and did the top-5 membership change? Tokens are identified by id
     (return_tokens_as_token_ids), not by decoded string.
The server must be ours (labsrv.identify("8G", 8)) and is exclusive to this run: vLLM enforces a per-start API key
(identify checks a keyless request gets 401) and client.py reads that key only while holding an exclusive client lock
that a second stage 13 client process cannot take; the request gauges below therefore count only this run's requests.
"Alone": /metrics shows 0 running and 0 waiting requests just before and just after the request; otherwise the run
fails. "While 7 others run": 7 background requests with ignore_eos and max_tokens 400 (so each decodes exactly 400
tokens and outlasts the measured one) are started; the measured request is sent only after /metrics shows exactly 7
running (the server is otherwise idle, so these are ours), and after it returns all 7 must still be running and none
may have failed. A round that misses any of this is retried up to 3 times, then the run fails — never reported as busy.
F compares, at every position up to and including the first one where the chosen tokens differ (both distributions
there follow the same token history), the chosen token's logprob (present in the other top-5 or not) and the top-5
membership.
What F can show: the numbers the API returns for the chosen token moved with batch composition. It cannot separate that
from any batch-dependence of the random draw; it does not prove the seed is handled per request.
Exit status: non-zero if any check failed or the body raised.
Run: MEM=2G run stage13/e26_seeds_batching.py > results/e26_seeds_batching.json   (server already running)
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labsrv  # noqa: E402
from client import MODEL, post  # noqa: E402

MSG = [{"role": "user", "content": "Write a short poem about memory hierarchies."}]
BASE = {"model": MODEL, "messages": MSG, "max_tokens": 40, "temperature": 1.0, "top_p": 0.9, "return_token_ids": True}
N_BG = 7


class Invalid(Exception):
    pass


def ask(timeout=120, **kw):
    return post("/v1/chat/completions", {**BASE, **kw}, timeout=timeout)["choices"][0]


load = labsrv.load


def alone(fn):
    if load() != (0.0, 0.0):
        raise Invalid(f"server not idle before an 'alone' request: {load()}")
    res = fn()
    after = load()
    if after != (0.0, 0.0):
        raise Invalid(f"server not idle after an 'alone' request: {after}")
    return res


def busy_once(fn):
    if load() != (0.0, 0.0):
        raise Invalid(f"server not idle before a busy round: {load()}")
    errors = []

    def bg(i):
        try:
            ask(messages=[{"role": "user", "content": f"Tell me a long story about fact number {i}."}],
                max_tokens=400, ignore_eos=True, seed=None, timeout=300)
        except Exception as e:  # noqa: BLE001 - recorded and invalidates the round
            errors.append(repr(e)[:200])
    ts = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(N_BG)]
    try:
        for t in ts:
            t.start()
        deadline = time.time() + 60
        while (seen := load())[0] < N_BG and time.time() < deadline and not errors:
            time.sleep(0.05)
        if seen != (float(N_BG), 0.0) or errors:
            raise Invalid(f"busy gate not met: running,waiting={seen} errors={errors}")
        res = fn()
        after = load()
        if after != (float(N_BG), 0.0):
            raise Invalid(f"background did not outlast the measured request: after={after} errors={errors}")
    finally:
        # every exit (also a failed gate) waits for this attempt's threads, so none can leak into a retry;
        # each background post has a 300 s total deadline (client.py), so this join is bounded
        for t in ts:
            t.join(timeout=330)
        if any(t.is_alive() for t in ts):
            raise RuntimeError("a background thread outlived its request deadline")   # not retried
    if errors:
        raise Invalid(f"background errors: {errors}")
    return res, {"running_before_send": seen[0], "running_after_return": after[0]}


def busy(fn, tries=3):
    last = None
    for _ in range(tries):
        try:
            return busy_once(fn)
        except Invalid as e:
            last = e
            drain = time.time() + 300
            while load() != (0.0, 0.0):   # let the previous round drain, bounded
                if time.time() > drain:
                    raise Invalid(f"server did not drain after a failed round: {load()}") from e
                time.sleep(0.5)
    raise last


def ids(c):
    return c["token_ids"]


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def greedy_lp():
    return ask(temperature=0, logprobs=True, top_logprobs=5, return_tokens_as_token_ids=True)["logprobs"]["content"]


def compare(a, b):
    """Positions 0..k where k is the first position whose chosen ids differ (or the end): there both distributions
    follow the same history. Per position: |delta| of a's chosen token's logprob (if b's top-5 has it; otherwise
    counted as missing), max |delta| over ids in both top-5 lists, whether the top-5 id sets differ."""
    sel = alt = 0.0
    n = member_changes = sel_missing = 0
    first_choice_diff = None
    for i, (x, y) in enumerate(zip(a, b)):
        n += 1
        xa = {t["token"]: t["logprob"] for t in x["top_logprobs"]}
        ya = {t["token"]: t["logprob"] for t in y["top_logprobs"]}
        if x["token"] in ya:
            sel = max(sel, abs(x["logprob"] - ya[x["token"]]))
        else:
            sel_missing += 1
        member_changes += set(xa) != set(ya)
        alt = max([alt] + [abs(xa[k] - ya[k]) for k in xa.keys() & ya.keys()])
        if x["token"] != y["token"]:
            first_choice_diff = i
            break
    return {"positions_compared": n, "len_a": len(a), "len_b": len(b), "first_choice_diff": first_choice_diff,
            "same_tokens_full_length": first_choice_diff is None and len(a) == len(b),
            "max_abs_diff_selected": sel, "selected_missing_in_other_top5": sel_missing,
            "max_abs_diff_top5_shared": alt, "positions_top5_membership_changed": member_changes}


out = {"experiment": "E26 seeds and batching"}
exc = None
try:
    out["server"] = labsrv.identify("8G", 8)
    a = [ids(alone(lambda: ask(seed=1234))) for _ in range(3)]
    out["A_seeded_alone_identical"] = len({tuple(x) for x in a}) == 1

    b, b_info = [], []
    for _ in range(3):
        c, info = busy(lambda: ask(seed=1234))
        b.append(ids(c)); b_info.append(info)
    out["B_seeded_while_busy_same_as_alone"] = [x == a[0] for x in b]
    out["B_first_differing_token"] = [first_diff(x, a[0]) for x in b]
    out["B_busy_check"] = b_info

    unseeded = [ids(alone(ask)) for _ in range(3)]
    out["C_unseeded_distinct_outputs_of_3"] = len({tuple(x) for x in unseeded})

    greedy = ids(alone(lambda: ask(temperature=0)))
    topk1 = ids(alone(lambda: ask(top_k=1, seed=7)))
    out["D_temperature0_equals_top_k_1"] = greedy == topk1

    e, e_info = [], []
    for _ in range(3):
        c, info = busy(lambda: ask(temperature=0))
        e.append(ids(c)); e_info.append(info)
    out["E_greedy_while_busy_same_as_alone"] = [x == greedy for x in e]
    out["E_first_differing_token"] = [first_diff(x, greedy) for x in e]
    out["E_busy_check"] = e_info

    lp_alone = alone(greedy_lp)
    out["F_alone_vs_alone"] = compare(lp_alone, alone(greedy_lp))
    f_rows = []
    for _ in range(3):
        lp_busy, info = busy(greedy_lp)
        f_rows.append({**compare(lp_alone, lp_busy), **info})
    out["F_alone_vs_busy"] = f_rows
except Exception as e:  # noqa: BLE001
    exc = labsrv.trace(e)
labsrv.finish(out, exc)
