# Kimi-K3.1-Pro — vLLM on MI308X

**Configuration** · Two nodes · TP8 × PP2 · INT4 experts · DSpark 3 · 1,048,576-token context · 256 scheduler slots

## Environment

| Component | Tested configuration |
| --- | --- |
| Compute | 2 hosts with 8 AMD Instinct MI308X GPUs each, gfx942, 80 active CUs and about 192 GiB per GPU. Dual EPYC 9654 per host. TP stays within each host. PP crosses hosts. |
| Network | Four 400 Gb/s RoCE Ethernet ports per host. One routable control interface and four active RDMA ports. |
| System | Ubuntu 24.04.4 LTS, kernels 6.8.0-147-generic and 6.8.0-149-generic, amdgpu 7.1.3.31500000, Docker 29.3.1 |
| Runtime | ROCm 10.0.0, PyTorch 2.13.0+rocm10.0.0, vLLM 0.0.0+mum.f5926fb, Triton 3.8.0+git669b31ac, FlyDSL 0.4.0 |
| Weights | [Kimi-K3.1-Pro](https://modelscope.cn/models/moonshotai/Kimi-K3.1-Pro) and [Kimi-K3.1-Pro-DSpark](https://modelscope.cn/models/Inferact/Kimi-K3.1-Pro-DSpark). Both directories are mounted read-only on both hosts. Supply the weights separately. |
| Precision | MXFP4 expert checkpoint converted to signed INT4 groups of 32, BF16 activations, fp8_ds_mla target cache, automatic draft cache dtype |
| Serving | 1,792 batched tokens, prefix caching, GPU memory fraction 0.87, three probabilistic draft tokens, block rejection sampling |
| Docker Hub index digest | `sha256:9b91de7cd43a6e5acd10e43c54ecc8494556a842874c714e31b4f19139574f8e` |
| Linux amd64 manifest | `sha256:4819bb780763bc6324036b3a342d6d36abe278d6438f0aa2d15ac9eda6c7cdfb` |
| Image config ID | `sha256:3ceef269dc811e9b4ebf4791e664f02305c801a44e8e7f736aab2254f0034795` |

The image includes the MI308X expert kernels, BF16 tuning table, cache and graph scheduling changes, and DSpark sampling changes. Docker with the containerd image store may show the index digest as its local image ID.

## Pull on both hosts

```bash
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-kimi-k3.1-pro-c16-20261217
```

## Prepare both hosts

Use a trusted, isolated cluster network. Permit the two hosts to reach each other for distributed rendezvous and dynamic worker connections. The API listens on loopback on rank 0. Verify the device names, GID type and traffic class against your fabric. The example assumes GID index 3 and traffic class 162. Use the same checkpoint revisions on both hosts. The following download commands use the ModelScope CLI and the recorded revision pins.

```bash
export MODEL=/models/Kimi-K3.1-Pro
export DRAFT=/models/Kimi-K3.1-Pro-DSpark
modelscope download --model moonshotai/Kimi-K3.1-Pro --revision 504a9051531552d2c42a1d3ca59fef9867753e3e --local_dir "$MODEL"
modelscope download --model Inferact/Kimi-K3.1-Pro-DSpark --revision 07cd878e5188922c26b6f7a026f0da063fe084d8 --local_dir "$DRAFT"
rocminfo | grep gfx942
rdma link show
ip -br addr
```

## Network settings

Set these variables in the launch shell on **each host**. Replace the example addresses and use the local interface and active ports from `ip -br addr` and `rdma link show`. The tested four-port setup used the following values.

```bash
export MASTER_ADDR=192.0.2.10
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME"
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA='=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1'
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TC=162
```

The leading `=` inside the HCA value selects exact device names. For eight active ports, replace the HCA line with the example below after checking the port names, GID index and traffic class on each host. The published results cover four ports per host.

```bash
export NCCL_IB_HCA='=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1,mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1'
```

## Launch

In the same Bash session used for the network settings, select the role for each host. Replace the example IP on rank 1 with its local address.

**Rank 0 · API host**

```bash
export RANK=0 VLLM_HOST_IP="$MASTER_ADDR"
endpoint=(--host 127.0.0.1 --port 18080)
```

**Rank 1 · Headless host**

```bash
export RANK=1 VLLM_HOST_IP=192.0.2.11
endpoint=(--headless)
```

**Run on both hosts**, first on rank 0 and immediately afterwards on rank 1. The image entrypoint is `vllm`. Set `HIP_VISIBLE_DEVICES` to override the default GPU indices 0–7.

```bash
docker run -d --pull never --name "kimi-k31-c16-r$RANK" \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --device /dev/infiniband --group-add video --cap-add IPC_LOCK \
  --ulimit memlock=-1 --security-opt seccomp=unconfined \
  --mount "type=bind,src=$MODEL,dst=/model,readonly" \
  --mount "type=bind,src=$DRAFT,dst=/draft,readonly" \
  --mount type=volume,src=k31-c16-comgr,dst=/root/.cache/comgr \
  --mount type=volume,src=k31-c16-inductor,dst=/tmp/torchinductor_root \
  -e "VLLM_USE_BREAKABLE_CUDAGRAPH=1" -e "FLYDSL_RUNTIME_CACHE_DIR=/tmp/k3lut3" \
  -e "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1" -e "NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}" \
  -e "NCCL_DEBUG=INFO" -e "NCCL_DEBUG_SUBSYS=INIT,NET" \
  -e "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" -e "OMP_NUM_THREADS=1" \
  -e "HF_HUB_OFFLINE=1" -e "TRANSFORMERS_OFFLINE=1" -e "VLLM_ROCM_USE_AITER=1" \
  -e "VLLM_ROCM_USE_AITER_FP4BMM=0" -e "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE" \
  -e "VLLM_WORKER_MULTIPROC_METHOD=spawn" -e "VLLM_ENGINE_READY_TIMEOUT_S=3600" \
  -e "VLLM_HOST_IP=$VLLM_HOST_IP" -e "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}" \
  -e "NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME" -e "NCCL_IB_HCA=$NCCL_IB_HCA" \
  -e "NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX" -e "NCCL_IB_TC=$NCCL_IB_TC" \
  docker.io/rocmatlas/rocm_vllm:gfx942-vllm-kimi-k3.1-pro-c16-20261217 serve /model \
  --served-model-name Kimi-K3.1-Pro --trust-remote-code --tensor-parallel-size 8 \
  --enable-batch-sharded-sampling --pipeline-parallel-size 2 --nnodes 2 --node-rank "$RANK" \
  --master-addr "$MASTER_ADDR" --master-port 29552 --distributed-executor-backend mp \
  --quantization-config '{"moe":{"weight":"int4_per_group_32"}}' --kv-cache-dtype fp8_ds_mla \
  --gpu-memory-utilization 0.87 --max-model-len 1048576 --max-num-seqs 256 \
  --max-num-batched-tokens 1792 --enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,96,128,160,192,224,256,288,320,352,384,416,448,480,512,544,576,608,640,672,704,736,768,800,832,864,896,928,960,992,1024]}' \
  --mm-encoder-tp-mode data --reasoning-parser kimi_k3 --tool-call-parser kimi_k3 \
  --enable-auto-tool-choice \
  "${endpoint[@]}" \
  --mamba-cache-mode align --enable-prompt-tokens-details \
  --speculative-config '{"method":"dspark","model":"/draft","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"auto","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --cudagraph-metrics
```

## Readiness and functional check

Watch both logs during model loading and graph capture. Run the HTTP checks on rank 0.

```bash
docker logs --tail 50 "kimi-k31-c16-r$RANK"
curl -fsS --retry 180 --retry-delay 5 --retry-connrefused http://127.0.0.1:18080/health
curl -fsS http://127.0.0.1:18080/v1/models
curl -fsS http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Kimi-K3.1-Pro","messages":[{"role":"user","content":"What is 7 times 8?"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Performance and validation

The [results CSV](vllm-results.csv) reports the arithmetic mean of the two warm runs. A non-streaming Python client measured 256 distinct ShareGPT first human turns in each run on 2026-12-17. The run used 16 concurrent requests and a 1,024-token generation cap. Inputs ranged from 991 to 1,057 tokens, averaging 1,023.83. Thinking was disabled. Sampling used temperature 0.6, top-p 0.95, repetition penalty 1.08 and natural EOS. Each request used seed 20261215 plus its zero-based index.

| Prefix state | Output tokens | Wall seconds | Output tok/s | Natural stops | Cached input tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold with shared prefixes | 169532 | 375.887276 | 451.018 | 177 | 2976 / 262100 |
| Warm 1 | 165261 | 280.759058 | 588.622 | 180 | 251968 / 262100 |
| Warm 2 | 168686 | 287.196042 | 587.355 | 163 | 251968 / 262100 |

The two warm runs produced 333,947 completion tokens in 567.9551 seconds, or **587.98 output tok/s** pooled. The client clock spans dispatch through the final response, including waiting, prefill and the tail. Tokens come from validated API usage, including model control tokens. Warm responses averaged 652.24 tokens. Prefix hits covered 96.13% of input tokens across 254 of 256 requests per warm run. The cold pass populated the cache. No preemptions or empty responses occurred. Five duplicate response texts appeared in each warm run. Repeated 8-gram fractions were 3.00% and 2.51%. No task accuracy score was measured. Mean TTFT comes from the server histogram sum delta divided by request count. Blank CSV fields were not reported by this client.

Measurements used the same optimized runtime files mounted into the serving image. All 26 files were compared byte for byte on both hosts and then embedded in the published image. The timing runs preceded packaging. They do not establish performance on new hosts or at other context lengths.

## Troubleshooting

If initialization stalls, check both rank logs, route selection, reachability of TCP 29552 and RDMA GID mappings. Verify that no other jobs occupy the selected GPUs. Check the image with the following command on each host.

```bash
docker run --rm --network none --entrypoint sha256sum docker.io/rocmatlas/rocm_vllm:gfx942-vllm-kimi-k3.1-pro-c16-20261217 --quiet -c /opt/kimi-release/optimized.sha256
```

The 256 slots are a scheduling limit. KV capacity depends on the active sequence lengths. The 1M context setting does not guarantee that 256 simultaneous full-length requests will fit. Allow several minutes for first startup. To stop this deployment, run `docker stop "kimi-k31-c16-r$RANK"` on each host. Use `docker start` to reuse the same settings. After changing network variables, remove the stopped container with `docker rm "kimi-k31-c16-r$RANK"` and repeat the [launch commands](#launch) on that host.
