"""E5: does a one-line code change reinstall every dependency? Layer order decides.

For each Dockerfile: build once (warm), then REPS times change app.py and rebuild; time each rebuild.
Recorded: docker version, builder in use, both image size figures Docker reports
(`docker image inspect .Size` and the `docker images` SIZE column), and the median rebuild time.
"""
import json, random, statistics, subprocess as sp, sys, time
from pathlib import Path

D = Path(__file__).resolve().parent / "docker"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

def sh(*a): return sp.run(a, check=True, capture_output=True, text=True, cwd=D)
def app(v): (D / "app.py").write_text(f'print("app {v}")\n')

def main():
    out = {"exp": "e5", "docker": sh("docker", "version", "--format", "{{.Server.Version}}").stdout.strip(),
           "buildx": sp.run(["docker", "buildx", "version"], capture_output=True).returncode == 0, "reps": REPS, "rows": []}
    for kind in ("good", "bad"):
        tag = f"lab-e5-{kind}"; app("v1")
        first = sh("docker", "build", "-f", f"Dockerfile.{kind}", "-t", tag, ".")
        times = []
        for i in range(REPS):
            app(f"v{i + 2}-{random.random()}")
            t = time.perf_counter(); sh("docker", "build", "-q", "-f", f"Dockerfile.{kind}", "-t", tag, "."); times.append(time.perf_counter() - t)
        out["rows"].append({"dockerfile": kind, "rebuild_s": times, "rebuild_median_s": statistics.median(times),
            "inspect_size_bytes": int(sh("docker", "image", "inspect", tag, "--format", "{{.Size}}").stdout),
            "images_size_column": sh("docker", "images", tag, "--format", "{{.Size}}").stdout.strip(),
            "legacy_builder_warning": "DEPRECATED" in first.stderr})
        sh("docker", "rmi", "-f", tag)
    app("v1")
    print(json.dumps(out))

if __name__ == "__main__":
    main()
