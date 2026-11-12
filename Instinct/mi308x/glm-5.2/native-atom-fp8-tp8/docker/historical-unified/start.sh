#!/usr/bin/env bash
set -euo pipefail

MODEL_KIND="${1:-}"
IMAGE="${IMAGE:-glm5-atom-unified:20260909}"
MODEL_ROOT="${MODEL_ROOT:-/volumes/oss2/models}"
RESULT_ROOT="${RESULT_ROOT:-/volumes/oss2/glm-unified-results}"
PORT="${PORT:-8000}"
RESTART_POLICY="${RESTART_POLICY:-no}"

mkdir -p "${RESULT_ROOT}" "${RESULT_ROOT}/atom-home-node3"

common_args=(
  --host 0.0.0.0
  --server-port "${PORT}"
  --trust-remote-code
  --tensor-parallel-size 8
  --block-size 16
  --method mtp
  --num-speculative-tokens 3
)

case "${MODEL_KIND}" in
  glm52)
    container_name="glm52-atom-unified"
    model_path="/data/models/GLM-5.2-FP8"
    model_args=(
      --model "${model_path}"
      --served-model-name GLM-5.2-FP8
      --kv_cache_dtype fp8
      --max-num-seqs 512
      --gpu-memory-utilization 0.83
      --cudagraph-capture-sizes '[1,2,4,8,16,32,64]'
      --no-enable-prefix-caching
      --online_quant_config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}'
    )
    runtime_env=(
      --env PATH=/opt/venv-glm52/bin:/root/.cargo/bin:/usr/local/go/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
      --env PYTHONPATH=/opt/ATOM-glm52:/opt/aiter-glm52
      --env ATOM_PROFILER_MORE=0
      --env AITER_BYPASS_TUNE_CONFIG=1
      --env AITER_LOG_LEVEL=WARNING
      --env AITER_QUICK_REDUCE_QUANTIZATION=INT4
      --env AITER_USE_FLYDSL_MOE_SORTING=1
      --env HOME=/data/results/atom-home-node3
      --env HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
      --env GPU_ARCHS=gfx942
      --workdir /opt/ATOM-glm52
    )
    container_args=(
      --group-add video
      --security-opt seccomp=unconfined
      --security-opt apparmor=unconfined
      --security-opt label=disable
      --cap-add CAP_SYS_ADMIN
      --cap-add CAP_SYS_PTRACE
      --ulimit stack=67108864:67108864
    )
    python_bin="/opt/venv-glm52/bin/python"
    ;;
  glm53)
    container_name="glm53-flash-atom-unified"
    model_path="/data/models/GLM-5.3-Flash"
    model_args=(
      --model "${model_path}"
      --served-model-name GLM-5.3-Flash
      --kv-cache-dtype bf16
      --index-cache-dtype bf16
      --max-model-len 131072
      --max-num-batched-tokens 16384
      --max-num-seqs 8
      --gpu-memory-utilization 0.92
      --cudagraph-capture-sizes '[1,2,4,8]'
    )
    runtime_env=(
      --env PATH=/opt/venv/bin:/root/.cargo/bin:/usr/local/go/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
      --env PYTHONPATH=/opt/ATOM-opt
      --workdir /opt/ATOM-opt
    )
    container_args=(
      --group-add video
      --group-add render
      --security-opt label=disable
    )
    python_bin="/opt/venv/bin/python"
    ;;
  *)
    echo "Usage: $0 {glm52|glm53}" >&2
    exit 2
    ;;
esac

if docker container inspect "${container_name}" >/dev/null 2>&1; then
  echo "Container ${container_name} already exists; run ./stop.sh ${MODEL_KIND} first." >&2
  exit 1
fi

docker run -d \
  --name "${container_name}" \
  --network host \
  --ipc host \
  --device /dev/kfd \
  --device /dev/dri \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=65536:524288 \
  --restart "${RESTART_POLICY}" \
  --mount "type=bind,src=${MODEL_ROOT},dst=/data/models,readonly" \
  --mount "type=bind,src=${RESULT_ROOT},dst=/data/results" \
  "${container_args[@]}" \
  "${runtime_env[@]}" \
  "${IMAGE}" \
  "${python_bin}" -m atom.entrypoints.openai_server \
  "${common_args[@]}" \
  "${model_args[@]}"

echo "Started ${container_name}; logs: docker logs -f ${container_name}"
