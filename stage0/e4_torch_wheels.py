"""E4: how big is "pip install torch"? CPU build vs the default PyPI build (Linux x86-64).

Fresh uv cache per build so the first install is a real download (cold); a second install into
a new venv reuses that cache (warm). Recorded: seconds, apparent venv size (du -sb), physical
bytes allocated by cache + both venvs together (du counts a hardlinked inode once), the link
count of the largest torch library, uv version and filesystem. Artifacts are deleted at the end
unless KEEP=1.
"""
import json, os, shutil, subprocess as sp, sys, time
from pathlib import Path

TORCH = "torch==2.9.1"
ROOT = Path(__file__).resolve().parent.parent / ".venvs" / "e4"

def sh(*a, **kw): return sp.run(a, check=True, capture_output=True, text=True, **kw).stdout.strip()
def du(*paths, apparent=False):
    flags = ["-sb"] if apparent else ["-s", "--block-size=1"]
    out = sh("du", "-c", *flags, *map(str, paths))
    return int(out.splitlines()[-1].split()[0])

def biggest_lib(venv):
    libs = list(venv.glob("lib/python*/site-packages/torch/lib/*.so*"))
    f = max(libs, key=lambda p: p.stat().st_size)
    st = f.stat()
    return {"file": f.name, "bytes": st.st_size, "links": st.st_nlink}

def main():
    if ROOT.exists(): shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True)
    out = {"exp": "e4", "torch": TORCH, "uv": sh("uv", "--version"),
           "filesystem": sh("stat", "-f", "-c", "%T", str(ROOT)), "rows": []}
    for build, idx in (("cpu", ["--index-url", "https://download.pytorch.org/whl/cpu"]), ("pypi-default", [])):
        cache = ROOT / f"cache-{build}"; env = dict(os.environ, UV_CACHE_DIR=str(cache))
        venvs = []
        for run in ("cold", "warm"):
            v = ROOT / f"{build}-{run}"; venvs.append(v)
            sh("uv", "venv", "-q", "--python", "3.12", str(v), env=env)
            t = time.perf_counter()
            sh("uv", "pip", "install", "-q", "--python", str(v / "bin/python"), *idx, TORCH, env=env)
            dt = time.perf_counter() - t
            ver = sh(str(v / "bin/python"), "-W", "ignore", "-c", "import torch;print(torch.__version__, torch.version.cuda)")
            out["rows"].append({"build": build, "run": run, "seconds": dt, "venv_apparent_bytes": du(v, apparent=True),
                                "torch": ver, "largest_lib": biggest_lib(v)})
        out["rows"].append({"build": build, "cache_apparent_bytes": du(cache, apparent=True),
                            "physical_bytes_cache_only": du(cache),
                            "physical_bytes_cache_plus_two_venvs": du(cache, *venvs)})
    if os.environ.get("KEEP") != "1": shutil.rmtree(ROOT)
    print(json.dumps(out))

if __name__ == "__main__":
    main()
