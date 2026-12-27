"""E10b: which code path runs the fp16 matmul on this CPU (no avx512_fp16).

One child process runs, with ONEDNN_VERBOSE=1, a 2048x2048 bf16 matmul and then
a 2048x2048 fp16 matmul (the E10 size). gdb stops it 3 times during the fp16
call (SIGUSR1 from a timer thread) and dumps every thread's backtrace plus the
instructions starting at the stopped thread's pc.
perf is blocked here (perf_event_paranoid=4) and ptrace_scope=1 forbids
attaching to a running process, so the target runs as gdb's child.
The script exits non-zero if gdb or the child fails or the evidence is incomplete.
Run: .venvs/lab/bin/python stage2/e10b_fp16_path.py > results/e10b_fp16_path.json
"""
import json, os, re, subprocess, sys, tempfile, textwrap

PY = sys.executable
N = 2048
TARGET = textwrap.dedent(f"""
    import torch, os, signal, threading, time
    signal.signal(signal.SIGUSR1, lambda *a: None)
    a = torch.randn({N}, {N}); b = torch.randn({N}, {N})
    print("PHASE bf16", flush=True)
    a.bfloat16() @ b.bfloat16()
    def poke():
        for _ in range(3):
            time.sleep(4); os.kill(os.getpid(), signal.SIGUSR1)
    ah, bh = a.half(), b.half()
    print("PHASE fp16", flush=True)
    threading.Thread(target=poke, daemon=True).start()
    t = time.perf_counter(); ah @ bh; print(f"FP16_SECONDS {{time.perf_counter()-t:.2f}}", flush=True)
""")
WAIT = ("futex", "cond_wait", "barrier_wait", "nanosleep", "poll", "select")
FRAME = re.compile(r"^#\d+\s+(?:0x[0-9a-f]+ in )?(.+?)(?: \(\))?(?: from \S+)?$", re.M)


def fail(msg, txt=""):
    sys.stderr.write(msg + "\n" + txt[-4000:] + "\n")
    sys.exit(1)


with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
    f.write(TARGET)
    target = f.name
cmd = ["gdb", "-batch", "-ex", "set debuginfod enabled off", "-ex", "set pagination off",
       "-ex", "handle SIGUSR1 stop print nopass", "-ex", "run"]
for _ in range(3):
    # x/16i $pc starts at a real instruction boundary (the stopped pc)
    cmd += ["-ex", "echo SAMPLE_BEGIN\\n", "-ex", "thread", "-ex", "x/16i $pc",
            "-ex", "thread apply all bt 8", "-ex", "echo SAMPLE_END\\n", "-ex", "continue"]
r = subprocess.run(cmd + ["--args", PY, target], capture_output=True, text=True,
                   env={**os.environ, "ONEDNN_VERBOSE": "1"})
os.unlink(target)
txt = r.stdout + "\n" + r.stderr
if r.returncode != 0:
    fail(f"gdb exited {r.returncode}", txt)
if "exited normally" not in txt:
    fail("child did not exit normally", txt)

# oneDNN exec lines, split by the phase markers the child printed
phase, execs = None, {"bf16": [], "fp16": []}
for line in r.stdout.splitlines():
    m = re.match(r"PHASE (\w+)", line)
    if m:
        phase = m.group(1)
    elif ",exec," in line and phase:
        execs[phase].append(line)

samples = []
for chunk in re.findall(r"SAMPLE_BEGIN\n(.*?)SAMPLE_END", txt, re.S):
    cur = re.search(r"\[Current thread is (\d+)", chunk)
    insns = [re.sub(r" <[^>]*>", "", l.strip())
             for l in re.findall(r"^(?:=>)?\s*0x[0-9a-f]+ <[^>]*>:\t.*$", chunk, re.M)]
    parts = re.split(r"^Thread (\d+) \(.*$", chunk, flags=re.M)
    per = {}
    for tid, body in zip(parts[1::2], parts[2::2]):
        frames = FRAME.findall(body)
        per[int(tid)] = frames
    in_gemm = [t for t, fr in per.items() if any("cpublas" in f or "gemm" in f for f in fr)]
    waiting = [t for t, fr in per.items() if any(w in f for f in fr[:4] for w in WAIT)]
    samples.append({
        "stopped_thread": int(cur.group(1)) if cur else None,
        "instructions_from_pc": insns,
        "main_thread_frames": [f[:240] for f in per.get(1, [])],
        "threads_total": len(per),
        "threads_with_gemm_in_stack": in_gemm,
        "threads_waiting_in_top4_frames": len(waiting),
        "threads_other": {t: [f[:160] for f in fr[:3]] for t, fr in per.items()
                          if t not in in_gemm and t not in waiting},
    })

m = re.search(r"FP16_SECONDS ([\d.]+)", txt)
if len(samples) != 3 or not m or not all(s["threads_total"] for s in samples):
    fail(f"expected 3 samples with threads and a timing line, got {len(samples)} / {bool(m)}", txt)
sec = float(m.group(1))
print(json.dumps({
    "experiment": "E10b fp16 matmul code path", "n": N,
    "onednn_exec_lines": execs,
    "gdb_samples": samples,
    "fp16_seconds_under_gdb": sec,
    "fp16_gflops_under_gdb": round(2 * N**3 / sec / 1e9, 3),
}, indent=1))
