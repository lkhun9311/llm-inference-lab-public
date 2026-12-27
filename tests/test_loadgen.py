"""Token accounting of stage14/loadgen.py on fake SSE streams (issue #3).

loadgen imports `engines` (Docker, servers) and stage 13's `client` (HTTP connection).
Both are replaced by stubs here, so the tests need no server, no GPU and no Docker.
time.perf_counter is replaced by a clock that advances 10ms per call, so TTFT, TPOT and E2E are exact.
"""
import json
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stage14"))

_engines = types.ModuleType("engines")
_engines.MODEL = "test-model"
_client = types.ModuleType("client")
_STREAM = []


class _Call:
    """Stand-in for stage 13's connection: replays _STREAM as raw byte chunks."""

    def __init__(self, *args):
        self.resp = types.SimpleNamespace(status=200)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def chunks(self):
        yield from _STREAM


_client._Call = _Call
with mock.patch.dict(sys.modules, {"engines": _engines, "client": _client}):
    import loadgen  # noqa: E402


def tok(text, finish=None):
    return {"choices": [{"text": text, "finish_reason": finish}]}


USAGE = {"choices": [], "usage": {"completion_tokens": 128, "prompt_tokens": 512}}


def sse(events, split_at=None):
    """Encode events as SSE lines; split_at cuts the byte stream into two chunks at that offset."""
    raw = b"".join(b"data: " + json.dumps(e).encode() + b"\n" for e in events) + b"data: [DONE]\n"
    return [raw] if split_at is None else [raw[:split_at], raw[split_at:]]


def run(chunks):
    _STREAM[:] = chunks
    ticks = iter(range(10_000))
    with mock.patch.object(loadgen.time, "perf_counter", lambda: next(ticks) * 0.01):
        return loadgen.one("prompt", 10)


class TokenAccounting(unittest.TestCase):
    def test_interior_empty_event_is_a_token(self):
        r = run(sse([tok("x")] * 60 + [tok("")] + [tok("x")] * 66 + [tok("x", "length"), USAGE]))
        self.assertEqual((r["events"], len(r["gaps"]), r["empty_events"]), (128, 127, 1))
        self.assertAlmostEqual(r["tpot"], 0.01)

    def test_empty_last_token_with_finish_reason_is_counted(self):
        # The server counted 128 tokens and 127 events carried text, so the empty final event is token 128.
        r = run(sse([tok("x")] * 127 + [tok("", "length"), USAGE]))
        self.assertEqual((r["events"], len(r["gaps"]), r["terminal_empty_token"]), (128, 127, True))
        self.assertAlmostEqual(r["tpot"], 0.01)
        self.assertAlmostEqual(r["e2e"], 1.28)

    def test_separate_end_marker_is_not_a_token(self):
        # 128 text events already match the server count, so the trailing empty event only marks the end.
        r = run(sse([tok("x")] * 127 + [tok("x", "length"), tok("", "stop"), USAGE]))
        self.assertEqual((r["events"], len(r["gaps"]), r["terminal_empty_token"]), (128, 127, False))
        self.assertAlmostEqual(r["e2e"], 1.28)

    def test_missing_usage_chunk_raises(self):
        with self.assertRaisesRegex(RuntimeError, "no usage chunk"):
            run(sse([tok("x")] * 128))

    def test_event_split_across_chunks(self):
        events = [tok("x")] * 127 + [tok("x", "length"), USAGE]
        r = run(sse(events, split_at=len(sse(events)[0]) // 2 + 3))
        self.assertEqual((r["events"], len(r["gaps"]), r["completion_tokens"]), (128, 127, 128))


if __name__ == "__main__":
    unittest.main()
