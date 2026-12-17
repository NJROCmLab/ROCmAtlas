#!/usr/bin/env bash
set -euo pipefail
: "${RANK:?Use 0 on the API node or 1 on the headless node}"
: "${MASTER_ADDR:?Set the API node IP on both hosts}"
: "${VLLM_HOST_IP:?Set the local host IP}"
: "${MODEL:?Set the absolute Kimi-K3.1-Pro directory}"
: "${DRAFT:?Set the absolute Kimi-K3.1-Pro-DSpark directory}"
: "${NCCL_SOCKET_IFNAME:?Set the local control interface}"
: "${NCCL_IB_HCA:?Set the local RDMA ports}"
: "${NCCL_IB_GID_INDEX:?Set the RoCE GID index}"
: "${NCCL_IB_TC:?Set the RoCE traffic class}"
case "$RANK" in
  0) test "$VLLM_HOST_IP" = "$MASTER_ADDR"
     endpoint=(--host 127.0.0.1 --port 18080) ;;
  1) test "$VLLM_HOST_IP" != "$MASTER_ADDR"
     endpoint=(--headless) ;;
  *) exit 2 ;;
esac
test -s "$MODEL/config.json" && test -s "$DRAFT/config.json" || exit 2
IMAGE=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-kimi-k3.1-pro-c16-20261217
docker image inspect "$IMAGE" --format '{{.Id}} {{range .RepoDigests}}{{println .}}{{end}}' | grep -F sha256:9b91de7cd43a6e5acd10e43c54ecc8494556a842874c714e31b4f19139574f8e >/dev/null || docker image inspect "$IMAGE" --format '{{.Id}}' | grep -Fxq sha256:3ceef269dc811e9b4ebf4791e664f02305c801a44e8e7f736aab2254f0034795
docker run -d --pull never --name "kimi-k31-c16-r$RANK" \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --device /dev/infiniband --group-add video --cap-add IPC_LOCK \
  --ulimit memlock=-1 --security-opt seccomp=unconfined \
  --mount "type=bind,src=$MODEL,dst=/model,readonly" \
  --mount "type=bind,src=$DRAFT,dst=/draft,readonly" \
  --mount type=volume,src=k31-c16-comgr,dst=/root/.cache/comgr \
  --mount type=volume,src=k31-c16-inductor,dst=/tmp/torchinductor_root \
  -e "VLLM_USE_BREAKABLE_CUDAGRAPH=1" \
  -e "FLYDSL_RUNTIME_CACHE_DIR=/tmp/k3lut3" \
  -e "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1" \
  -e "NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}" \
  -e "NCCL_DEBUG=INFO" \
  -e "NCCL_DEBUG_SUBSYS=INIT,NET" \
  -e "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
  -e "OMP_NUM_THREADS=1" \
  -e "HF_HUB_OFFLINE=1" \
  -e "TRANSFORMERS_OFFLINE=1" \
  -e "VLLM_ROCM_USE_AITER=1" \
  -e "VLLM_ROCM_USE_AITER_FP4BMM=0" \
  -e "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE" \
  -e "VLLM_WORKER_MULTIPROC_METHOD=spawn" \
  -e "VLLM_ENGINE_READY_TIMEOUT_S=3600" \
  -e "VLLM_HOST_IP=$VLLM_HOST_IP" \
  -e "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}" \
  -e "NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME" \
  -e "NCCL_IB_HCA=$NCCL_IB_HCA" \
  -e "NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX" \
  -e "NCCL_IB_TC=$NCCL_IB_TC" \
  "$IMAGE" serve /model \
  --served-model-name Kimi-K3.1-Pro \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-batch-sharded-sampling \
  --pipeline-parallel-size 2 \
  --nnodes 2 \
  --node-rank "$RANK" \
  --master-addr "$MASTER_ADDR" \
  --master-port 29552 \
  --distributed-executor-backend mp \
  --quantization-config '{"moe":{"weight":"int4_per_group_32"}}' \
  --kv-cache-dtype fp8_ds_mla \
  --gpu-memory-utilization 0.87 \
  --max-model-len 1048576 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 1792 \
  --enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,96,128,160,192,224,256,288,320,352,384,416,448,480,512,544,576,608,640,672,704,736,768,800,832,864,896,928,960,992,1024]}' \
  --mm-encoder-tp-mode data \
  --reasoning-parser kimi_k3 \
  --tool-call-parser kimi_k3 \
  --enable-auto-tool-choice \
  "${endpoint[@]}" \
  --mamba-cache-mode align \
  --enable-prompt-tokens-details \
  --speculative-config '{"method":"dspark","model":"/draft","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"auto","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --cudagraph-metrics
