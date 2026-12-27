#!/usr/bin/env bash
# Start / stop the vLLM CPU server for stage 13 in a capped container — the docker counterpart of the capped run() in the README.
#   memory   hard limit, no swap (--memory = --memory-swap); start refused unless MemAvailable >= limit + 4 GiB
#            (a snapshot, not a reservation — re-checked right before docker run)
#   cpu      a ceiling (--cpus, default 8 of 32) plus a low weight (--cpu-shares 205) so the other projects on this
#            PC (kind clusters on the same docker daemon) keep their CPU. --cpuset LIST (e.g. 8-15) confines the
#            container to those CPUs; with --cpuset alone there is no quota, and both may be given together.
#            vLLM's OMP threads follow the affinity list, so a quota alone leaves them pinned to cores outside any
#            limit (stage 14 E29)
#   identity one name (llmlab-vllm), label llmlab.owner=llm-inference-lab; stop/start refuse a container without it
#   shm      --shm-size 1g (vLLM's engine message queue needs ~160 MiB; docker's default is 64 MiB). The container's
#            own tmpfs, charged to its memory limit — not --ipc=host
#   offline  image pinned by digest with --pull=never; Hugging Face cache mounted read-only at the refs/main snapshot
#   ready    "started" only after /v1/models answers (timeout); on failure prints the logs and State.OOMKilled
#   lock     the exclusive ~/.cache/llmlab/client.lock that client.py holds; start/stop refuse while another process
#            holds it (a driver passes its own locked descriptor as LLMLAB_LOCK_FD)
#   daemon   DOCKER_HOST must be unset and DOCKER_CONTEXT is forced to default = unix:///var/run/docker.sock
#   access   a fresh random API key per start (VLLM_API_KEY via a 0600 --env-file, never on a command line), kept in
#            $KEYDIR/api-key (0600); vLLM then refuses /v1 requests without it. client.py reads the key only while it
#            holds an exclusive flock (one client process at a time), so while an experiment measures the server, the
#            requests on it are the experiment's own (/metrics and /health stay open, read-only)
#   env      --env K=V passes one of VLLM_CPU_OMP_THREADS_BIND / VLLM_CPU_NUM_OF_RESERVED_CPU to the container (others
#            refused)
#   one      refuses to start while the stage 14 SGLang container (llmlab-sglang) exists: one engine on the CPUs at a time
# usage: stage13/serve.sh start <model-repo-id> [--mem 8G] [--kv 2] [--cpus 8] [--cpuset 8-15] [--env K=V]... [-- extra vllm args...]
#        stage13/serve.sh stop
set -euo pipefail
NAME=llmlab-vllm
LABEL=llmlab.owner=llm-inference-lab
PORT=18000
IMAGE=vllm/vllm-openai-cpu@sha256:0314b8a7594a3fc54e8a0c3ca1ba0c9257302bfb546abfb49a2d6107d2d0767f   # v0.27.1-x86_64
HUB=$HOME/.cache/huggingface/hub
KEYDIR=$HOME/.cache/llmlab
die() { echo "serve.sh: $*" >&2; exit 2; }
# local daemon only: memory, cache and readiness checks here are local, so docker must be too
[ -z "${DOCKER_HOST:-}" ] || die "DOCKER_HOST is set; this script checks local memory and must use the local daemon"
export DOCKER_CONTEXT=default   # overrides a selected remote context (docker context use / DOCKER_CONTEXT)
ep=$(docker context inspect default --format '{{.Endpoints.docker.Host}}') || die "docker context inspect failed"
[ "$ep" = unix:///var/run/docker.sock ] || die "default docker context points at $ep, not the local socket"

# one stage 13 client at a time: the same exclusive flock client.py takes. A driver that already holds it passes its
# locked descriptor (LLMLAB_LOCK_FD, inherited); anyone else must take it here, or nothing is changed.
(umask 077; mkdir -p "$KEYDIR")
LOCK=$KEYDIR/client.lock
if [ -n "${LLMLAB_LOCK_FD:-}" ]; then
  [[ $LLMLAB_LOCK_FD =~ ^[0-9]+$ ]] && [ "$(readlink -f "/proc/$$/fd/$LLMLAB_LOCK_FD")" = "$(readlink -f "$LOCK")" ] \
    || die "LLMLAB_LOCK_FD=$LLMLAB_LOCK_FD is not an open descriptor of $LOCK"
  flock -n "$LLMLAB_LOCK_FD" || die "the inherited descriptor does not hold $LOCK"
else
  exec 9>>"$LOCK"
  flock -n 9 || die "another stage 13 client holds $LOCK; not touching the server"
fi

# STATE=absent|present and OWNER; anything other than a confirmed absence or presence is an error, not "absent"
probe() {
  local out
  if out=$(docker inspect --format '{{index .Config.Labels "llmlab.owner"}}' "$NAME" 2>&1); then STATE=present; OWNER=$out
  elif [[ ${out,,} == *"no such object"* || ${out,,} == *"no such container"* ]]; then STATE=absent; OWNER=
  else die "docker inspect $NAME failed: $out"; fi
}

if [ "${1:-}" = stop ]; then
  probe
  if [ $STATE = absent ]; then echo "serve.sh: $NAME does not exist"; exit 0; fi
  [ "$OWNER" = llm-inference-lab ] || die "$NAME exists but is not ours (label $LABEL missing); not touching it"
  docker stop --time 20 "$NAME" >/dev/null || die "docker stop failed"
  docker rm "$NAME" >/dev/null || die "docker rm failed"
  rm -f "$KEYDIR/api-key" "$KEYDIR/api-key.env" "$KEYDIR/api-key.hdr"
  echo "serve.sh: stopped and removed $NAME"; exit 0
fi
[ "${1:-}" = start ] || die "usage: serve.sh start <model-repo-id> [--mem 8G] [--kv 2] [--cpus 8] [--cpuset 8-15] [-- vllm args] | serve.sh stop"
shift
[ $# -ge 1 ] || die "start needs a model repo id"
model=$1; shift
mem=8G; kv=2; cpus=; cpuset=; extra=(); envopt=()
while [ $# -gt 0 ]; do
  case $1 in
    --mem|--kv|--cpus|--cpuset) [ $# -ge 2 ] || die "$1 needs a value"
      case $1 in --mem) mem=$2;; --kv) kv=$2;; --cpus) cpus=$2;; --cpuset) cpuset=$2;; esac; shift 2 ;;
    --env) [ $# -ge 2 ] || die "--env needs K=V"
      [[ $2 =~ ^(VLLM_CPU_OMP_THREADS_BIND=[0-9,-]+|VLLM_CPU_NUM_OF_RESERVED_CPU=[0-9]+)$ ]] || die "--env $2 is not allowed"
      envopt+=(-e "$2"); shift 2 ;;
    --) shift; extra=("$@"); break ;;
    *) die "unknown option $1" ;;
  esac
done
[[ $mem =~ ^([1-9][0-9]?)G$ ]] && [ "${BASH_REMATCH[1]}" -le 48 ] || die "--mem must be 1G..48G"; mem_gib=${mem%G}
[[ $kv =~ ^[1-9][0-9]?$ ]] && [ "$kv" -lt "$mem_gib" ] || die "--kv (GiB of KV cache) must be below --mem"
cpuopt=(); cpudesc=
if [ -n "$cpuset" ]; then
  # a plain list of CPU ids in range 0..nproc-1 (docker would accept more forms; keep it checkable)
  [[ $cpuset =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || die "--cpuset must look like 8-15 or 8-11,24-27"
  ncpu=$(nproc --all)
  for part in ${cpuset//,/ }; do a=${part%-*}; b=${part#*-}
    [ "$a" -le "$b" ] && [ "$b" -lt "$ncpu" ] || die "--cpuset range $part is outside 0..$((ncpu-1))"; done
  cpuopt=(--cpuset-cpus "$cpuset"); cpudesc="cpuset $cpuset"
fi
if [ -n "$cpus" ] || [ -z "$cpuset" ]; then   # no option at all = the stage 13 default, --cpus 8
  cpus=${cpus:-8}
  [[ $cpus =~ ^[1-9][0-9]?$ ]] && [ "$cpus" -le 16 ] || die "--cpus must be 1..16"
  cpuopt+=(--cpus "$cpus"); cpudesc="${cpudesc:+$cpudesc, }cpus $cpus"
fi

repo_dir=$HUB/models--${model//\//--}
[ -r "$repo_dir/refs/main" ] || die "$model is not in the local Hugging Face cache (no refs/main)"
rev=$(<"$repo_dir/refs/main")
[[ $rev =~ ^[0-9a-f]{40}$ ]] && [ -d "$repo_dir/snapshots/$rev" ] || die "snapshot $rev for $model not found"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE is not present locally (no pulls here)"
probe
[ $STATE = absent ] || die "a container named $NAME already exists (owner: ${OWNER:-none}); stop it first"
if other=$(docker inspect --format '{{.Name}}' llmlab-sglang 2>&1); then die "llmlab-sglang exists ($other); one engine at a time"
elif [[ ${other,,} != *"no such object"* && ${other,,} != *"no such container"* ]]; then die "docker inspect llmlab-sglang failed: $other"; fi
ss -ltn | awk '{print $4}' | grep -q ":$PORT\$" && die "port $PORT is in use"

check_mem() {
  local avail; avail=$(awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo)
  echo "serve.sh: resources — RAM $(awk '/^MemTotal:/{printf "%d",$2/1048576}' /proc/meminfo)G, available ${avail}G, load $(cut -d' ' -f1-3 /proc/loadavg)" >&2
  [ "$avail" -ge $((mem_gib + 4)) ] || die "only ${avail} GiB available; --mem $mem needs $((mem_gib + 4)) GiB"
}
check_mem
(umask 077; mkdir -p "$KEYDIR"
 key=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
 printf '%s' "$key" > "$KEYDIR/api-key"
 printf 'VLLM_API_KEY=%s\n' "$key" > "$KEYDIR/api-key.env"
 printf 'Authorization: Bearer %s\n' "$key" > "$KEYDIR/api-key.hdr")
check_mem   # again immediately before starting (still not a reservation)
docker run -d --pull=never --name "$NAME" --label "$LABEL" --env-file "$KEYDIR/api-key.env" \
  --memory "$mem" --memory-swap "$mem" "${cpuopt[@]}" --cpu-shares 205 \
  --shm-size 1g \
  -p "127.0.0.1:$PORT:8000" \
  -v "$HUB:/hf/hub:ro" -e HF_HUB_OFFLINE=1 -e HF_HOME=/hf \
  -e VLLM_CPU_KVCACHE_SPACE="$kv" "${envopt[@]+"${envopt[@]}"}" \
  "$IMAGE" "/hf/hub/models--${model//\//--}/snapshots/$rev" --served-model-name "$model" --dtype bfloat16 \
  "${extra[@]+"${extra[@]}"}" >/dev/null || die "docker run failed"

echo "serve.sh: waiting for vLLM to answer on 127.0.0.1:$PORT ..." >&2
ready_by=$((SECONDS + 240))   # one overall readiness deadline; each probe and sleep is capped to the time left
while [ $SECONDS -lt $ready_by ]; do
  left=$((ready_by - SECONDS)); [ $left -ge 1 ] || break
  if curl -fsS -m $(( left < 10 ? left : 10 )) -H "@$KEYDIR/api-key.hdr" "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "serve.sh: ready — $NAME ($model @ ${rev:0:12}, mem $mem, kv ${kv}GiB, $cpudesc) on 127.0.0.1:$PORT" >&2
    exit 0
  fi
  left=$((ready_by - SECONDS)); [ $left -ge 1 ] || break
  st=$(timeout $(( left < 10 ? left : 10 )) docker inspect --format '{{.State.Status}} oom={{.State.OOMKilled}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null || echo "unknown (inspect failed or timed out)")
  left=$((ready_by - SECONDS))
  case $st in running*) [ $left -ge 1 ] && sleep $(( left < 2 ? left : 2 )) ;; unknown*) ;; *) timeout 15 docker logs --tail 40 "$NAME" >&2 2>&1 || true; die "container is not running: $st" ;; esac
done
timeout 15 docker logs --tail 40 "$NAME" >&2 2>&1 || true   # diagnostics, bounded (15 s) after the 240 s deadline
die "not ready after 240 s; the container is left in place for inspection (serve.sh stop to remove it)"
