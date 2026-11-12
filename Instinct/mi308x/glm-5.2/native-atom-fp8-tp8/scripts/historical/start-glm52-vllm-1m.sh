#!/usr/bin/env bash
set -euo pipefail

name="glm52_vllm_1m"
image="rocm/atom-dev:vllm-v0.25.1-nightly_20260802"

docker rm -f "$name" >/dev/null 2>&1 || true

docker run -d \
  --name "$name" \
  --network host \
  --ipc host \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e VLLM_PLUGINS='' \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
  -v /volumes/oss2/models:/data/models:ro \
  -v /volumes/oss2/glm5-atom-results:/data/results \
  --entrypoint vllm \
  "$image" serve /data/models/GLM-5.2-FP8 \
    --served-model-name GLM-5.2-FP8 \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 8 \
    --trust-remote-code \
    --kv-cache-dtype fp8_e4m3 \
    --max-model-len 1048576 \
    --max-num-seqs 1 \
    --max-num-batched-tokens 16384 \
    --gpu-memory-utilization 0.92 \
    --kv-cache-memory-bytes 48G \
    --cpu-offload-gb 32 \
    --cpu-offload-params experts \
    --no-enable-prefix-caching

echo "Started $name; follow logs with: docker logs -f $name"
