"""E35: does tensor parallelism give the single-process model's answers, and what does each rank hold?

The 12-head 124M model (openai-community/gpt2) at TP = 1, 2, 4 and SmolLM2-135M (9 heads, 3 KV heads) at TP = 1, 3,
fp32, the stage 3 prompts, 64 new greedy tokens, 2 threads per rank.
  - prefill logits over every prompt position: max |TP - single process| (stage 4 forward_cached)
  - greedy tokens: TP vs stage 4 generate_cached, first differing position
  - per rank: sharded weight bytes, KV cache bytes for the run, all-reduce calls
Summing partial products across ranks changes the order of additions, so fp32 logits may differ in the last bits.
Run: MEM=8G run stage18/e35_tp_correctness.py > results/e35_tp_correctness.json
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tp import Comm, TPShard, forward_tp, generate_tp, init_group, launch  # noqa: E402
from kvcache import KVCache, forward_cached, generate_cached  # noqa: E402
from models import GPT2, Llama, snapshot, revision  # noqa: E402
from generate import PROMPTS  # noqa: E402

NEW = 64
THREADS = 2
MODELS = {"gpt2": (GPT2, "openai-community/gpt2", [1, 2, 4]),
          "smollm2_135m": (Llama, "HuggingFaceTB/SmolLM2-135M", [1, 3])}


def rank_main(rank, world, port, q, name, prompts_ids):
    torch.set_num_threads(THREADS)
    init_group(rank, world, port)
    cls, repo, _ = MODELS[name]
    full = cls.from_hf(repo, dtype=torch.float32)
    s = TPShard(full, rank, world)
    del full
    comm = Comm(world)
    rows = []
    for ids in prompts_ids:
        ids = torch.tensor([ids])
        cache = s.cache(1, ids.size(1))
        pre = forward_tp(s, ids, cache, comm, last_only=False)[0].numpy()
        cache = s.cache(1, ids.size(1) + NEW)
        toks = generate_tp(s, ids, NEW, comm, cache=cache)[0].tolist()   # the cache measured is the one used
        rows.append((pre, toks, cache.k.nbytes + cache.v.nbytes))
    if rank == 0:
        q.put({"rows": rows, "weight_bytes_sharded": s.nbytes_sharded(), "all_reduce_calls": comm.calls,
               "heads_local": s.h_loc, "kv_heads_local": s.kv_loc, "ffn_local": s.f_loc})


if __name__ == "__main__":
    out = {"experiment": "E35 tensor parallel correctness", "torch": torch.__version__, "new_tokens": NEW,
           "threads_per_rank": THREADS, "prompts": PROMPTS, "models": {}}
    for name, (cls, repo, worlds) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(snapshot(repo))
        prompts_ids = [tok(p).input_ids for p in PROMPTS]
        torch.set_num_threads(THREADS)
        m = cls.from_hf(repo, dtype=torch.float32)
        ref = []
        for ids in prompts_ids:
            t = torch.tensor([ids])
            with torch.inference_mode():
                pre = forward_cached(m, t, KVCache.for_model(m, 1, t.size(1), torch.float32), last_only=False)[0]
            ref.append((pre, generate_cached(m, t, NEW)[0].tolist()))
        res = {"revision": revision(repo), "tp": {}}
        for world in worlds:
            r = launch(world, rank_main, name, prompts_ids)
            per = []
            for (pre, toks, kv_bytes), (rpre, rtoks), ids in zip(r["rows"], ref, prompts_ids):
                d = [i for i, (a, b) in enumerate(zip(toks, rtoks)) if a != b]
                per.append({"prefill_max_abs_diff": (torch.from_numpy(pre) - rpre).abs().max().item(),
                            "prefill_argmax_agree": int((torch.from_numpy(pre).argmax(-1) == rpre.argmax(-1)).sum()),
                            "prompt_tokens": len(ids), "tokens_equal": not d,
                            "first_diff": (d[0] - len(ids)) if d else None, "kv_cache_bytes_per_rank": kv_bytes})
            res["tp"][world] = {k: v for k, v in r.items() if k != "rows"} | {"prompts": per}
            print(name, world, [p["tokens_equal"] for p in per], [p["prefill_max_abs_diff"] for p in per],
                  file=sys.stderr, flush=True)
        out["models"][name] = res
    print(json.dumps(out, indent=1))
