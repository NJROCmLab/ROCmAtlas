#!/usr/bin/env bash
set -euo pipefail

container="atom_glm52"
log_file="/data/results/glm52-1m-server.log"

docker exec "$container" bash -lc \
  "pkill -TERM -f '^python -m atom.entrypoints.openai_server' 2>/dev/null || true"

for _ in $(seq 1 60); do
  if ! docker exec "$container" pgrep -f '^python -m atom.entrypoints.openai_server' >/dev/null; then
    break
  fi
  sleep 1
done

if docker exec "$container" pgrep -f '^python -m atom.entrypoints.openai_server' >/dev/null; then
  echo "Existing ATOM server did not stop within 60 seconds" >&2
  exit 1
fi

docker exec -d "$container" bash -lc "
  exec python -m atom.entrypoints.openai_server \
    --model /data/models/GLM-5.2-FP8 \
    --served-model-name GLM-5.2-FP8 \
    --host 0.0.0.0 \
    --server-port 8000 \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --kv-cache-dtype fp8 \
    --index-cache-dtype fp8 \
    --block-size 16 \
    --max-model-len 1048576 \
    --max-num-seqs 32 \
    --gpu-memory-utilization 0.92 \
    --cudagraph-capture-sizes '[1,2,4,8,16,32]' \
    --no-enable-prefix-caching \
    --online-quant-config '{\"global_quant_config\":\"ptpc_fp8\",\"exclude_layer\":[\"lm_head\",\"model.embed_tokens\",\"*.mlp.gate\"]}' \
    --num-speculative-tokens 3 \
    --method mtp \
    >'$log_file' 2>&1
"

echo "GLM-5.2 1M server started; log: $log_file"
