#!/usr/bin/env bash
# Start / stop the SGLang CPU server for stage 14 — the SGLang counterpart of stage13/serve.sh, with the same guards:
#   memory   hard limit, no swap; start refused unless MemAvailable >= limit + 4 GiB (re-checked right before docker run)
#   cpu      --cpuset LIST (required, e.g. 8-15) plus a low weight (--cpu-shares 205) so other projects keep priority.
#            SGLang binds one OMP thread per allowed CPU (preflight log: local_omp_cpuid=8..15)
#   identity name llmlab-sglang, label llmlab.owner=llm-inference-lab; stop/start refuse a container without it.
#            Publishes 127.0.0.1:18000 like serve.sh, so stage13/client.py talks to whichever engine is up — and start
#            refuses while llmlab-vllm exists (one engine on the CPUs at a time)
#   shm      --shm-size 1g; offline: image pinned by digest, --pull=never, HF cache read-only, HF_HUB_OFFLINE=1
#   lock     the same exclusive ~/.cache/llmlab/client.lock (inherited LLMLAB_LOCK_FD or taken here)
#   daemon   DOCKER_HOST must be unset; DOCKER_CONTEXT forced to default = unix:///var/run/docker.sock
#   access   a fresh random API key per start in $KEYDIR/api-key (0600).
#            SGLang reads the key only from --api-key (no environment variable), so it is on the command line of the
#            docker CLI and the server process: /proc/<pid>/cmdline shows it to every local user, not only this account.
#            Inside the container the server listens on 0.0.0.0; Docker publishes the port on the host's loopback only.
#            The key changes every start (code review, issue #7).
#   fixed    --device cpu --dtype bfloat16 --tp 1 --disable-overlap-schedule (the CPU docs' launch line), --enable-metrics;
#            further SGLang args after `--`
#   ready    after /v1/models answers with the key (one 240 s deadline); on failure prints logs and State.OOMKilled
# usage: stage14/sglang.sh start <model-repo-id> --cpuset 8-15 [--mem 8G] [-- extra sglang args...]
#        stage14/sglang.sh stop
set -euo pipefail
NAME=llmlab-sglang
OTHER=llmlab-vllm
LABEL=llmlab.owner=llm-inference-lab
PORT=18000
IMAGE=lmsysorg/sglang@sha256:f22c18d175270ad1aa63ff6298a4d5a79954520863d5eab6862f94728c2d18df   # v0.5.23-xeon
HUB=$HOME/.cache/huggingface/hub
KEYDIR=$HOME/.cache/llmlab
die() { echo "sglang.sh: $*" >&2; exit 2; }
[ -z "${DOCKER_HOST:-}" ] || die "DOCKER_HOST is set; this script checks local memory and must use the local daemon"
export DOCKER_CONTEXT=default
ep=$(docker context inspect default --format '{{.Endpoints.docker.Host}}') || die "docker context inspect failed"
[ "$ep" = unix:///var/run/docker.sock ] || die "default docker context points at $ep, not the local socket"

(umask 077; mkdir -p "$KEYDIR")
LOCK=$KEYDIR/client.lock
if [ -n "${LLMLAB_LOCK_FD:-}" ]; then
  [[ $LLMLAB_LOCK_FD =~ ^[0-9]+$ ]] && [ "$(readlink -f "/proc/$$/fd/$LLMLAB_LOCK_FD")" = "$(readlink -f "$LOCK")" ] \
    || die "LLMLAB_LOCK_FD=$LLMLAB_LOCK_FD is not an open descriptor of $LOCK"
  flock -n "$LLMLAB_LOCK_FD" || die "the inherited descriptor does not hold $LOCK"
else
  exec 9>>"$LOCK"
  flock -n 9 || die "another client holds $LOCK; not touching the server"
fi

# probe NAME -> STATE=absent|present, OWNER; any other inspect failure is an error
probe() {
  local out
  if out=$(docker inspect --format '{{index .Config.Labels "llmlab.owner"}}' "$1" 2>&1); then STATE=present; OWNER=$out
  elif [[ ${out,,} == *"no such object"* || ${out,,} == *"no such container"* ]]; then STATE=absent; OWNER=
  else die "docker inspect $1 failed: $out"; fi
}

if [ "${1:-}" = stop ]; then
  probe "$NAME"
  if [ $STATE = absent ]; then echo "sglang.sh: $NAME does not exist"; exit 0; fi
  [ "$OWNER" = llm-inference-lab ] || die "$NAME exists but is not ours (label $LABEL missing); not touching it"
  docker stop --time 20 "$NAME" >/dev/null || die "docker stop failed"
  docker rm "$NAME" >/dev/null || die "docker rm failed"
  rm -f "$KEYDIR/api-key" "$KEYDIR/api-key.env" "$KEYDIR/api-key.hdr"
  echo "sglang.sh: stopped and removed $NAME"; exit 0
fi
[ "${1:-}" = start ] || die "usage: sglang.sh start <model-repo-id> --cpuset 8-15 [--mem 8G] [-- sglang args] | sglang.sh stop"
shift
[ $# -ge 1 ] || die "start needs a model repo id"
model=$1; shift
mem=8G; cpuset=; extra=()
while [ $# -gt 0 ]; do
  case $1 in
    --mem|--cpuset) [ $# -ge 2 ] || die "$1 needs a value"; case $1 in --mem) mem=$2;; --cpuset) cpuset=$2;; esac; shift 2 ;;
    --) shift; extra=("$@"); break ;;
    *) die "unknown option $1" ;;
  esac
done
[[ $mem =~ ^([1-9][0-9]?)G$ ]] && [ "${BASH_REMATCH[1]}" -le 48 ] || die "--mem must be 1G..48G"; mem_gib=${mem%G}
[ -n "$cpuset" ] || die "--cpuset is required"
[[ $cpuset =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || die "--cpuset must look like 8-15 or 8-11,24-27"
ncpu=$(nproc --all)
for part in ${cpuset//,/ }; do a=${part%-*}; b=${part#*-}
  [ "$a" -le "$b" ] && [ "$b" -lt "$ncpu" ] || die "--cpuset range $part is outside 0..$((ncpu-1))"; done

repo_dir=$HUB/models--${model//\//--}
[ -r "$repo_dir/refs/main" ] || die "$model is not in the local Hugging Face cache (no refs/main)"
rev=$(<"$repo_dir/refs/main")
[[ $rev =~ ^[0-9a-f]{40}$ ]] && [ -d "$repo_dir/snapshots/$rev" ] || die "snapshot $rev for $model not found"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE is not present locally (no pulls here)"
probe "$NAME"; [ $STATE = absent ] || die "a container named $NAME already exists (owner: ${OWNER:-none}); stop it first"
probe "$OTHER"; [ $STATE = absent ] || die "$OTHER exists; one engine at a time (stage13/serve.sh stop)"
ss -ltn | awk '{print $4}' | grep -q ":$PORT\$" && die "port $PORT is in use"

check_mem() {
  local avail; avail=$(awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo)
  echo "sglang.sh: resources — RAM $(awk '/^MemTotal:/{printf "%d",$2/1048576}' /proc/meminfo)G, available ${avail}G, load $(cut -d' ' -f1-3 /proc/loadavg)" >&2
  [ "$avail" -ge $((mem_gib + 4)) ] || die "only ${avail} GiB available; --mem $mem needs $((mem_gib + 4)) GiB"
}
check_mem
(umask 077
 key=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
 printf '%s' "$key" > "$KEYDIR/api-key"
 printf 'Authorization: Bearer %s\n' "$key" > "$KEYDIR/api-key.hdr")
key=$(<"$KEYDIR/api-key")
check_mem
docker run -d --pull=never --name "$NAME" --label "$LABEL" \
  --memory "$mem" --memory-swap "$mem" --cpuset-cpus "$cpuset" --cpu-shares 205 \
  --shm-size 1g \
  -p "127.0.0.1:$PORT:30000" \
  -v "$HUB:/hf/hub:ro" -e HF_HUB_OFFLINE=1 -e HF_HOME=/hf \
  "$IMAGE" python3 -m sglang.launch_server \
  --model-path "/hf/hub/models--${model//\//--}/snapshots/$rev" --served-model-name "$model" \
  --device cpu --dtype bfloat16 --tp 1 --disable-overlap-schedule --enable-metrics \
  --host 0.0.0.0 --port 30000 --api-key "$key" \
  "${extra[@]+"${extra[@]}"}" >/dev/null || die "docker run failed"

echo "sglang.sh: waiting for SGLang to answer on 127.0.0.1:$PORT ..." >&2
ready_by=$((SECONDS + 240))
while [ $SECONDS -lt $ready_by ]; do
  left=$((ready_by - SECONDS)); [ $left -ge 1 ] || break
  if curl -fsS -m $(( left < 10 ? left : 10 )) -H "@$KEYDIR/api-key.hdr" "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "sglang.sh: ready — $NAME ($model @ ${rev:0:12}, mem $mem, cpuset $cpuset) on 127.0.0.1:$PORT" >&2
    exit 0
  fi
  left=$((ready_by - SECONDS)); [ $left -ge 1 ] || break
  st=$(timeout $(( left < 10 ? left : 10 )) docker inspect --format '{{.State.Status}} oom={{.State.OOMKilled}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null || echo "unknown (inspect failed or timed out)")
  left=$((ready_by - SECONDS))
  case $st in running*) [ $left -ge 1 ] && sleep $(( left < 2 ? left : 2 )) ;; unknown*) ;; *) timeout 15 docker logs --tail 40 "$NAME" >&2 2>&1 || true; die "container is not running: $st" ;; esac
done
timeout 15 docker logs --tail 40 "$NAME" >&2 2>&1 || true
die "not ready after 240 s; the container is left in place for inspection (sglang.sh stop to remove it)"
