"""E25: vLLM's OpenAI-compatible API on CPU — does it answer the same as transformers, and is greedy repeatable?

Server: stage13/serve.sh start Qwen/Qwen2.5-0.5B-Instruct --mem 8G --kv 2 --cpus 8 (vLLM 0.27.1 CPU, bf16).
Before anything, labsrv.identify("8G", 8) ties the endpoint to that container (owner label, pinned image digest,
port, exact limits and vLLM arguments, API key, /v1/models root == the container's snapshot path); the model
revision and the KV budget used below come from the container, not from the local cache's mutable refs/main.
A  KV capacity: num_gpu_blocks x block_size from /metrics (vllm:cache_config_info) and the "KV cache size" log line,
   vs the stage 4 formula 2 x layers x kv_heads x head_dim x bytes per token, floored to whole blocks.
B  greedy (temperature 0), 3 prompts x 48 new tokens, each asked 3 times: identical generated token ids every time?
   (and identical prompt ids — if those differ the run fails)
   (return_token_ids: vLLM's own generated ids, including a stop token if it ended on one)
C  the same prompts through transformers (bf16, greedy, CPU, inside this capped process). First the prompt ids
   transformers builds are compared with the prompt ids vLLM reports (prompt_token_ids); only if they are equal is
   the first differing generated position reported (over the full length; a length-only difference counts at the
   shorter length). Any missing observation or prompt mismatch makes the run exit non-zero.
Run: MEM=4G run stage13/e25_api_basics.py > results/e25_api_basics.json   (server already running)
"""
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labsrv  # noqa: E402
from client import MODEL, post  # noqa: E402

PROMPTS = ["What is the capital of France? Answer in one sentence.",
           "Write a Python function that returns the n-th Fibonacci number.",
           "Explain what a KV cache is in two sentences."]
NEW = 48
out = {"experiment": "E25 vLLM API basics"}
problems = []
exc = None
try:
    srv = labsrv.identify("8G", 8)
    out["server"] = srv
    snap = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/") + srv["revision"]

    # A: capacity
    ci = labsrv.cache_info()
    block, blocks = int(ci["block_size"]), int(ci["num_gpu_blocks"])
    log = subprocess.run(["docker", "logs", "--tail", "400", labsrv.NAME], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=30).stdout
    m = re.search(r"KV cache size: ([\d,]+) tokens", log)
    del log
    cfg = json.load(open(snap + "/config.json"))
    per_tok = 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * (cfg["hidden_size"] // cfg["num_attention_heads"]) * 2
    budget = int(srv["kv_gib"] * 1024 ** 3)
    formula = budget // per_tok // block * block
    logged = int(m.group(1).replace(",", "")) if m else None
    if logged is None:
        problems.append("KV cache size line not in the last 400 log lines")
    out["A_capacity"] = {"metrics_blocks": blocks, "block_size": block, "metrics_tokens": blocks * block,
                         "logged_tokens": logged, "kv_budget_bytes": budget, "formula_bytes_per_token_bf16": per_tok,
                         "formula_tokens_whole_blocks": formula, "metrics_minus_formula": blocks * block - formula}

    # B: greedy repeatability on generated token ids
    rows = []
    for p in PROMPTS:
        resp = [post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": p}],
                                              "temperature": 0, "max_tokens": NEW, "return_token_ids": True})
                for _ in range(3)]
        ids3 = {tuple(r["choices"][0]["token_ids"]) for r in resp}
        prompts3 = {tuple(r["prompt_token_ids"]) for r in resp}
        if len(prompts3) != 1:
            problems.append(f"vLLM prompt ids differ across the 3 runs for {p[:30]!r}")
        rows.append({"prompt": p, "identical_3_runs": len(ids3) == 1 and len(prompts3) == 1,
                     "prompt_ids_identical_3_runs": len(prompts3) == 1,
                     "finish_reason": resp[0]["choices"][0]["finish_reason"],
                     "text": resp[0]["choices"][0]["message"]["content"],
                     "_vl": resp[0]["choices"][0]["token_ids"], "_vp": resp[0]["prompt_token_ids"]})
    out["B_greedy_repeat"] = rows

    # C: transformers greedy on the same prompt ids
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap)
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval()
    for r in rows:
        vl_ids, vl_prompt = r.pop("_vl"), r.pop("_vp")
        ids = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)["input_ids"]   # transformers 5: a dict
        r["prompt_ids_equal_vllm"] = ids[0].tolist() == vl_prompt
        r["prompt_len"] = len(vl_prompt)
        if not r["prompt_ids_equal_vllm"]:
            problems.append(f"prompt ids differ for {r['prompt'][:30]!r}; generated ids not compared")
            continue
        with torch.inference_mode():
            g = model.generate(ids, max_new_tokens=NEW, do_sample=False)
        hf_ids = g[0, ids.size(1):].tolist()
        n = min(len(hf_ids), len(vl_ids))
        r["first_differing_token_vs_transformers"] = next(
            (i for i in range(n) if hf_ids[i] != vl_ids[i]), None if len(hf_ids) == len(vl_ids) else n)
        r["hf_text"] = tok.decode(hf_ids, skip_special_tokens=True)
        r["vllm_len"], r["hf_len"] = len(vl_ids), len(hf_ids)
        r["vllm_last_id"], r["hf_last_id"] = vl_ids[-1], hf_ids[-1]
        r["eos_ids"] = model.generation_config.eos_token_id
except Exception as e:  # noqa: BLE001
    exc = labsrv.trace(e)
labsrv.finish(out, exc, None, problems)
