#!/usr/bin/env bash
# Record the machine facts the pages quote (CPU, clocks, memory, Python, Docker, uv, filesystem).
python3 - <<'PY'
import json, subprocess as sp
def sh(c): return sp.run(c, shell=True, capture_output=True, text=True).stdout.strip()
print(json.dumps({"lscpu": {l.split(":",1)[0].strip(): l.split(":",1)[1].strip() for l in sh("lscpu").splitlines() if ":" in l and l.split(":")[0].strip() in ("Model name","CPU(s)","Core(s) per socket","Thread(s) per core","CPU max MHz","CPU min MHz")},
  "mem_total_kib": int(sh("grep MemTotal /proc/meminfo").split()[1]), "kernel": sh("uname -r"), "os": sh(". /etc/os-release; echo $PRETTY_NAME"),
  "python3": sh("python3 -c 'import sys;print(sys.version.split()[0], sys._is_gil_enabled())'"),
  "switch_interval_s": float(sh("python3 -c 'import sys;print(sys.getswitchinterval())'")),
  "mp_start_method": sh("python3 -c 'import multiprocessing as m;print(m.get_start_method())'"),
  "docker": sh("docker version --format '{{.Server.Version}}'"), "uv": sh("uv --version"),
  "fs_workspace": sh("stat -f -c %T ."), "nvidia_smi": sh("command -v nvidia-smi") or None, "date": sh("date -Iseconds")}, ensure_ascii=False))
PY
