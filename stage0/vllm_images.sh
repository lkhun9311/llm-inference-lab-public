#!/usr/bin/env bash
# Save identity and per-layer byte sizes of the local vLLM images the stage 0-2 page charts.
python3 - <<'PY'
import json, subprocess as sp
def sh(*a): return sp.run(a, capture_output=True, text=True, check=True).stdout
ids = sorted(set(sh("docker", "images", "-q", "--filter", "reference=vllm/*").split()))
out = []
for i in ids:
    ins = json.loads(sh("docker", "image", "inspect", i))[0]
    hist = [json.loads(l) for l in sh("docker", "history", "--no-trunc", "--human=false", "--format", "{{json .}}", i).splitlines()]
    out.append({"id": ins["Id"], "repo_tags": ins.get("RepoTags"), "repo_digests": ins.get("RepoDigests"), "created": ins["Created"],
                "os_arch": f'{ins["Os"]}/{ins["Architecture"]}', "inspect_size_bytes": ins["Size"],
                "env": [e for e in ins["Config"]["Env"] if e.startswith(("CUDA_VERSION", "VLLM_"))],
                "layers": sorted(({"bytes": int(h["Size"]), "created_by": h["CreatedBy"][:600]} for h in hist), key=lambda h: -h["bytes"])})
print(json.dumps({"exp": "vllm_images", "images": out}, ensure_ascii=False))
PY
