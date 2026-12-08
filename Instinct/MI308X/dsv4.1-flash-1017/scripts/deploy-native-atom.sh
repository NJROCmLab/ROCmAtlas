#!/usr/bin/env bash
# Portable TP4 launcher. No GPU binding unless GPU_IDS is explicitly supplied.
set -euo pipefail
action=${1:-plan}
case "$action" in plan|check|start|stop) ;; *) echo 'Usage: deploy-native-atom.sh [plan|check|start|stop]' >&2; exit 2;; esac
: "${MODEL_DIR:?Set MODEL_DIR to the checkpoint directory}"
: "${RESULT_DIR:?Set RESULT_DIR to a fresh writable directory}"
GPU_IDS=${GPU_IDS:-}
if [[ -n "$GPU_IDS" ]]; then
  GPU_IDS=$(python3 - "$GPU_IDS" <<'PYCODE'
import re,sys
v=[x for x in re.split(r'[,\s]+',sys.argv[1].strip()) if x]
if len(v)!=4 or any(not x.isdigit() for x in v) or len(set(map(int,v)))!=4:
 raise SystemExit('GPU_IDS must contain four distinct nonnegative indices')
print(','.join(str(int(x)) for x in v))
PYCODE
)
fi
IFS=',' read -r -a gpu_ids <<< "$GPU_IDS"
MODEL_DIR=$(realpath -m -- "$MODEL_DIR")
RESULT_DIR=$(realpath -m -- "$RESULT_DIR")
[[ "$MODEL_DIR$RESULT_DIR" != *:* && "$MODEL_DIR$RESULT_DIR" != *$'\n'* ]]
image=${ATOM_IMAGE:-docker.io/rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261204}
expected_image=sha256:3c7fdc7824407c9cc623f48368aac9440b0abd58b27cec150e9526e43d1392f0
name=${CONTAINER_NAME:-atom-dsv41-1017-native}
token=PLAN_ONLY

preflight() {
  [[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/model.safetensors.index.json" ]]
  [[ "$(docker image inspect "$image" --format '{{.Id}}')" == "$expected_image" ]]
  selection=()
  if [[ -n "$GPU_IDS" ]]; then selection=(--gpu "${gpu_ids[@]}"); fi
  amd-smi process "${selection[@]}" --json | python3 -c '
import json,sys
rows=json.load(sys.stdin);expected=set(sys.argv[1:])
if (expected and {str(r.get("gpu")) for r in rows}!=expected) or len(rows)<4:
 raise SystemExit("Cannot verify GPU process inventory")
if any(r.get("process_list") != [{"process_info":"No running processes detected"}] for r in rows):
 raise SystemExit("Visible/selected GPU has a process; reserve idle GPUs or set GPU_IDS")
' "${gpu_ids[@]}"
  python3 -c 'import socket
for p in (18597,18598):
 with socket.socket() as s:s.bind(("127.0.0.1",p))'
}

command=(docker create --name "$name" --network host --ipc host --group-add video
  --security-opt label=disable --ulimit memlock=-1:-1
  --ulimit nofile=65536:524288 --ulimit stack=67108864:67108864
  --device /dev/kfd --device /dev/dri
  -v "$MODEL_DIR:/models/DeepSeek-V4.1-Flash-1017:ro")
if [[ -n "$GPU_IDS" ]]; then command+=(-e "HIP_VISIBLE_DEVICES=$GPU_IDS"); fi
for mapping in traces:/traces audit:/native-audit cache/jit:/root/.aiter/aiter-jit cache/triton:/triton-cache cache/engram:/root/.cache/atom/engram cache/flydsl:/app/aiter-test/aiter/jit/flydsl_cache; do
  command+=(-v "$RESULT_DIR/${mapping}:rw")
done
# Clear machine-specific visibility inherited from the bundled image. The
# optional HIP selection is supplied above; otherwise visibility is unrestricted.
launch_env=(-u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES)
if [[ -z "$GPU_IDS" ]]; then launch_env+=(-u HIP_VISIBLE_DEVICES); fi
server_args=(-u -m atom.entrypoints.openai_server --model /models/DeepSeek-V4.1-Flash-1017 --served-model-name DeepSeek-V4.1-Flash-1017 --host 127.0.0.1 --server-port 18597 --port 18598 --tensor-parallel-size 4 --data-parallel-size 1 --kv-cache-dtype bf16 --index-cache-dtype fp8 --max-model-len 262144 --max-num-batched-tokens 12288 --max-num-seqs 256 --gpu-memory-utilization 0.95 --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes '[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32]' --torch-profiler-dir /traces --method dspark --num-speculative-tokens 23 --disable-uvicorn-access-log --timeout-keep-alive 120 --no-enable_prefix_caching)
command+=(--entrypoint /usr/bin/env)

if [[ "$action" == plan ]]; then
  printf '%q ' "${command[@]}" --label "com.rocmatlas.deployment=$token" "$image" "${launch_env[@]}" /opt/venv/bin/python3 "${server_args[@]}"; printf '\n'
  exit 0
fi
if [[ "$action" == check ]]; then preflight; echo 'Preflight passed; no container created'; exit 0; fi
if [[ "$action" == start ]]; then
  mkdir -p "$RESULT_DIR"
else
  [[ -d "$RESULT_DIR" ]]
fi
exec 9>"$RESULT_DIR/deployment.lock"
flock -n 9
if [[ "$action" == start ]]; then
  [[ ! -e "$RESULT_DIR/container.id" && ! -e "$RESULT_DIR/deployment.token" ]]
  preflight
  token=$(python3 -c 'import uuid;print(uuid.uuid4())')
  printf '%s\n' "$token" > "$RESULT_DIR/deployment.token"
  for path in traces audit cache/jit cache/triton cache/engram cache/flydsl; do mkdir -p "$RESULT_DIR/$path"; done
  cid=$("${command[@]}" --label "com.rocmatlas.deployment=$token" "$image" "${launch_env[@]}" /opt/venv/bin/python3 "${server_args[@]}")
  [[ "$cid" =~ ^[0-9a-f]{64}$ ]]
  printf '%s\n' "$cid" > "$RESULT_DIR/container.id"
  docker start "$cid"
  docker inspect "$cid" --format '{{.State.StartedAt}}' > "$RESULT_DIR/container.started"
  echo 'Loading; inspect logs and /health before sending requests. Quality/SLO not revalidated.'
else
  cid=$(cat "$RESULT_DIR/container.id")
  [[ "$cid" =~ ^[0-9a-f]{64}$ ]]
  read -r actual actual_image actual_token actual_started < <(docker inspect "$cid" --format '{{.Id}} {{.Image}} {{index .Config.Labels "com.rocmatlas.deployment"}} {{.State.StartedAt}}')
  [[ "$actual" == "$cid" && "$actual_image" == "$expected_image" ]]
  [[ "$actual_token" == "$(cat "$RESULT_DIR/deployment.token")" ]]
  [[ "$actual_started" == "$(cat "$RESULT_DIR/container.started")" ]]
  docker stop --timeout 120 "$cid"
fi
