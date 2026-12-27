"""The one request manifest every stage 14 client reads (stage 14 design review, finding 7).

Each prompt is 512 words drawn from the tokenizer's own single-token words (" word" = one token), so the text
re-encodes to exactly the ids it was built from (checked per prompt; a prompt that does not round-trip is redrawn).
Every prompt is unique, and a run takes a disjoint slice, so no prompt is ever sent twice (finding 2: no prefix-cache
reuse across points, repetitions or warm-ups even if caching were on).

The file is deterministic from (tokenizer revision, n, seed, lengths) and lives outside the repo
(~/.cache/llmlab/stage14/manifest.jsonl, about 3 KB per prompt); results record its sha256.

usage (under a memory cap, see README): stage14/e30a_manifest.py N SEED  -> writes the file, prints one JSON line (count, sha256, samples)
"""
import hashlib
import json
import os
import random
import sys

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
INPUT_LEN, OUTPUT_LEN = 512, 128
PATH = os.path.expanduser("~/.cache/llmlab/stage14/manifest.jsonl")


def snapshot_dir():
    d = os.path.expanduser(f"~/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/{REVISION}")
    if not os.path.isdir(d):
        raise RuntimeError(f"tokenizer snapshot {d} missing")
    return d


def word_ids(tok):
    """Token ids whose text is a space followed by 3-8 lowercase ASCII letters and that encode back to themselves."""
    out = []
    for t, i in tok.get_vocab().items():
        s = tok.decode([i])
        w = s[1:]
        if s.startswith(" ") and 3 <= len(w) <= 8 and w.isascii() and w.isalpha() and w.islower():
            if tok.encode(s, add_special_tokens=False) == [i]:
                out.append(i)
    return sorted(out)


def build(n, seed):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snapshot_dir())
    words = word_ids(tok)
    rng = random.Random(seed)
    rows, seen, redrawn = [], set(), 0
    while len(rows) < n:
        ids = [rng.choice(words) for _ in range(INPUT_LEN)]
        text = tok.decode(ids)
        if tok.encode(text, add_special_tokens=False) != ids or text in seen:
            redrawn += 1
            if redrawn > n:
                raise RuntimeError(f"{redrawn} prompts failed the round trip; the word list is not stable")
            continue
        seen.add(text)
        rows.append({"prompt": text, "output_tokens": OUTPUT_LEN})
    return rows, {"vocab_words": len(words), "redrawn": redrawn}


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: e30a_manifest.py N SEED   (the recorded manifest: 20000 1415)")
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    rows, info = build(n, seed)
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows).encode()
    tmp = PATH + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, PATH)
    print(json.dumps({"path": PATH, "count": n, "seed": seed, "sha256": hashlib.sha256(data).hexdigest(),
                      "bytes": len(data), "model": MODEL, "revision": REVISION, "input_len": INPUT_LEN,
                      "output_len": OUTPUT_LEN, **info, "first_prompt_head": rows[0]["prompt"][:120]}))


if __name__ == "__main__":
    main()
