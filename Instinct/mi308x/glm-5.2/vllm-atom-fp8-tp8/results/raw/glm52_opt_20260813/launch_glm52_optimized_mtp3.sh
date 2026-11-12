#!/bin/bash
set -euo pipefail

export VLLM_ROCM_USE_AITER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NCCL_NET_GDR_LEVEL=5
export VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1
export VLLM_USE_MODELSCOPE=0
export VLLM_NO_WEIGHT_PREFETCH=1
export AITER_USE_FLYDSL_MOE_SORTING=1
export AITER_QUICK_REDUCE_QUANTIZATION=FP
export VLLM_SKIP_EMBEDDING_SHARING=1

MODEL=/data/models/GLM-5.2-FP8
LOG=/data/models/glm52_opt_20260813/final_mtp3/server.log

exec vllm serve "$MODEL" \
  --host localhost \
  --port 8000 \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 8 \
  --block-size 128 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 131072 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 65536 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --linear-backend aiter \
  --moe-backend aiter \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --speculative-config.method mtp \
  --speculative-config.num_speculative_tokens 3 \
  --chat-template-content-format openai \
  >> "$LOG" 2>&1
