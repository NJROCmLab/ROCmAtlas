#!/usr/bin/env bash
# Four-GPU launcher for the bundled native ATOM image. Default: plan only.
set -euo pipefail
action=${1:-plan}
case "$action" in plan|check|start|stop) ;; *) echo 'Usage: deploy-native-atom.sh [plan|check|start|stop]' >&2; exit 2;; esac
: "${MODEL_DIR:?Set MODEL_DIR to the checkpoint directory}"
: "${RESULT_DIR:?Set RESULT_DIR to a fresh writable directory}"
: "${GPU_UUIDS:?Set four GPU UUIDs, comma-separated}"
read -r -a gpu_ids <<< "${GPU_IDS:-0 1 2 3}"
read -r -a nodes <<< "${RENDER_NODES:-128 136 144 152}"
IFS=',' read -r -a uuids <<< "$GPU_UUIDS"
if [[ ${#gpu_ids[@]} -ne 4 || ${#nodes[@]} -ne 4 || ${#uuids[@]} -ne 4 ]]; then
  echo 'Exactly four GPU IDs, render nodes and UUIDs are required' >&2; exit 2
fi
python3 - "${gpu_ids[@]}" "${nodes[@]}" "${uuids[@]}" <<'PY'
import sys
for start in (1,5,9):
 if len({v.lower() for v in sys.argv[start:start+4]})!=4:
  raise SystemExit('Four distinct GPU IDs, nodes and UUIDs are required')
PY
MODEL_DIR=$(realpath -m -- "$MODEL_DIR")
RESULT_DIR=$(realpath -m -- "$RESULT_DIR")
[[ "$MODEL_DIR$RESULT_DIR" != *:* && "$MODEL_DIR$RESULT_DIR" != *$'\n'* ]]
image=${ATOM_IMAGE:-docker.io/cubeforge/rocm_atom:gfx942-atom-dsv41-1017-20261204}
expected_image=sha256:3c7fdc7824407c9cc623f48368aac9440b0abd58b27cec150e9526e43d1392f0
name=${CONTAINER_NAME:-atom-dsv41-1017-native}
token=PLAN_ONLY

preflight() {
  [[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/model.safetensors.index.json" ]]
  [[ "$(docker image inspect "$image" --format '{{.Id}}')" == "$expected_image" ]]
  bdfs=()
  for i in 0 1 2 3; do
    [[ "${nodes[$i]}" =~ ^[0-9]+$ && "${gpu_ids[$i]}" =~ ^[0-9]+$ ]]
    p=/sys/class/drm/renderD${nodes[$i]}/device
    [[ "$(cat "$p/product_name")" == *MI308X* && "$(cat "$p/device")" == 0x74a2 ]]
    actual_uuid=GPU-$(cat "$p/unique_id")
    [[ "${actual_uuid,,}" == "${uuids[$i],,}" ]]
    bdfs+=("$(basename "$(readlink -f "$p")")")
    (( $(cat "$p/mem_info_vram_used") < 1073741824 ))
    [[ "$(cat "$p/power_dpm_force_performance_level")" == auto ]]
    [[ "$(cat "$p/ptl/ptl_enable")" == enabled && "$(cat "$p/ptl/ptl_format")" == VECTOR,F8 ]]
  done
  # Query the PCI devices selected by DRM nodes, then verify their GPU IDs.
  # This binds process checks, ROCR UUIDs and the devices passed to Docker.
  amd-smi process --gpu "${bdfs[@]}" --json | python3 -c '
import json,sys
rows=json.load(sys.stdin)
if len(rows)!=4 or {str(r.get("gpu")) for r in rows}!=set(sys.argv[1:]):
 raise SystemExit("GPU_IDS do not match the selected DRM PCI devices")
if any(r.get("process_list") != [{"process_info":"No running processes detected"}] for r in rows):
 raise SystemExit("Selected GPU has a process; reserve idle GPUs first")
' "${gpu_ids[@]}"
  python3 -c 'import socket
for p in (18597,18598):
 with socket.socket() as s:s.bind(("127.0.0.1",p))'
}

command=(docker create --name "$name" --network host --ipc host --group-add video
  --security-opt label=disable --ulimit memlock=-1:-1
  --ulimit nofile=65536:524288 --ulimit stack=67108864:67108864
  --device /dev/kfd -e "ROCR_VISIBLE_DEVICES=$GPU_UUIDS" -e HIP_VISIBLE_DEVICES=0,1,2,3
  -v "$MODEL_DIR:/models/DeepSeek-V4.1-Flash-1017:ro")
for node in "${nodes[@]}"; do command+=(--device "/dev/dri/renderD$node:/dev/dri/renderD$node:rwm"); done
for mapping in traces:/traces audit:/native-audit cache/jit:/root/.aiter/aiter-jit cache/triton:/triton-cache cache/engram:/root/.cache/atom/engram cache/flydsl:/app/aiter-test/aiter/jit/flydsl_cache; do
  command+=(-v "$RESULT_DIR/${mapping}:rw")
done

if [[ "$action" == plan ]]; then
  printf '%q ' "${command[@]}" --label "com.rocmatlas.deployment=$token" "$image"; printf '\n'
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
  cid=$("${command[@]}" --label "com.rocmatlas.deployment=$token" "$image")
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
