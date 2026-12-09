# Qwen3.8-Flash-Next-FP8 — Native ATOM on two MI308X GPUs

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 2 × AMD Instinct MI308X, 192 GiB HBM each, gfx942 with 80 enabled CUs, SPX/NPS1, single-hop XGMI and the same host NUMA node |
| Software | Ubuntu 24.04.4 LTS, Linux `6.8.0-149-generic`, amdgpu `7.1.3.31500000`, ROCm 7.2.4, PyTorch `2.10.0+rocm7.2.4.git3d3aa833`, native ATOM `0.1.11.dev79+gcccc96a03` |
| Docker Hub image | Publication pending. The measurements use a local runtime image and an external AITER worktree. |
| Model | [Qwen/Qwen3.8-Flash-Next-FP8](https://modelscope.cn/models/Qwen/Qwen3.8-Flash-Next-FP8) from ModelScope, with 131 Safetensors shards. The immutable upstream revision and full weight checksum were unavailable. |
| Precision | FP8 block-scaled weights, 128 × 128 blocks, dynamic activation quantization on eligible paths. The AITER MoE log reports gfx942 FP8 E4M3 FNUZ and BF16 output. The runtime uses BF16 KV cache. |
| Runtime | TP2/EP2, DP1, PP1, 16,384-token context, four maximum sequences, 8,192 maximum batched tokens, 0.75 GPU memory utilization and prefix caching disabled. The n-gram table occupies about 47.7 GiB of page-locked host memory. |
| Decode | Native MTP with three draft tokens, decode graphs captured for batches 1–4, `ATOM_ENABLE_REPLAYSSM=0` |
| AITER and CK | AITER `9f3cba25ee1117e8152112e46b8984d94c90b676` and CK `f93c029e09f67c983696eecac8e0e0350f3dbb54` with the validated AITER working copy and gfx942 JIT modules |

Mount the checkpoint read-only at `/models/qwen` and the validated AITER
worktree at `/app/aiter-test`. Both are external to the measured image. The
deployment script checks the model configuration and index, indexed shard
presence and two key overlay source files. The hashes in the script identify
those files only.

## Pull the deployment image

The Docker Hub tag and registry manifest digest have yet to be published.
Reproduction currently requires access to the validated local image and
AITER worktree. The measured node used local OCI image ID
`sha256:aed1fd3930e4ad546f3f3d789b07e9e248d4b45ea876d30020cbb7eb4b2c4826`.
When transferring an approved offline image archive, load it with
`docker load --input "$ATOM_IMAGE_ARCHIVE"` and set `ATOM_IMAGE` to the
loaded local reference.

## Start the service

Pick two idle MI308X render devices using `amd-smi list` and
`/dev/dri/by-path/*-render`. Use absolute paths for the model and AITER
worktree. The two host devices are numbered 0 and 1 inside the container.
The [deployment script](scripts/deploy.sh) implements the launch below and
supports `--dry-run`.

```bash
MODEL_DIR=/path/to/Qwen3.8-Flash-Next-FP8
AITER_DIR=/path/to/validated-aiter-worktree
GPU_DEVICE_0=$(readlink -f /dev/dri/by-path/pci-0000:45:00.0-render)
GPU_DEVICE_1=$(readlink -f /dev/dri/by-path/pci-0000:4a:00.0-render)
ATOM_IMAGE=sha256:aed1fd3930e4ad546f3f3d789b07e9e248d4b45ea876d30020cbb7eb4b2c4826

docker run -d --pull never --name qwen38-flash-next \
  --device /dev/kfd --device "$GPU_DEVICE_0" --device "$GPU_DEVICE_1" \
  --group-add video --ipc=host --network bridge \
  --publish 127.0.0.1:19380:19380 \
  -e CUDA_VISIBLE_DEVICES=0,1 -e GPU_ARCH_LIST=gfx942 -e ATOM_ENABLE_REPLAYSSM=0 \
  --mount "type=bind,source=$MODEL_DIR,target=/models/qwen,readonly" \
  --mount "type=bind,source=$AITER_DIR,target=/app/aiter-test" \
  --log-opt max-size=50m --log-opt max-file=3 \
  --entrypoint python3 "$ATOM_IMAGE" -m atom.entrypoints.openai_server \
  --model /models/qwen --trust-remote-code -tp 2 --enable-expert-parallel \
  --max-model-len 16384 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.75 --no-enable-prefix-caching \
  --server-port 19380 --port 30152 --method mtp --num-speculative-tokens 3

docker logs --tail 50 qwen38-flash-next
curl --fail http://127.0.0.1:19380/health
curl --fail http://127.0.0.1:19380/v1/models
curl --fail http://127.0.0.1:19380/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/models/qwen","prompt":"The result of 17 + 25 is","temperature":0,"max_tokens":48}'
```

Wait for the API to finish model load and graph capture before checking
health. The smoke prompt should return 42. To shut it down, run
`docker stop qwen38-flash-next`.

## Performance results

[native-atom-results.csv](native-atom-results.csv) contains the two measured
points and follows the repository's [benchmark results format](../../../BENCHMARK_RESULTS_FORMAT.md).

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | 2026-12-09, two MI308X GPUs, native ATOM `0.1.11.dev79+gcccc96a03` |
| Dataset / workload | ATOM `benchmark_serving`, synthetic random token prompts, streaming OpenAI completions through its `vllm` client adapter |
| Input / output | Exactly 1,024 or 8,192 input tokens and 1,024 generated tokens per measured request |
| Concurrency / parallelism | C1, TP2/EP2 |
| Requests / rounds | Ten measured requests and one round per point. All twenty requests completed. |
| Warmups | One initial probe and one explicit unmeasured warmup per point |
| Request rate / seed | Unthrottled arrivals with C1 enforced, seed 0 |
| Sampling / cache | Temperature 0, ignore EOS, prefix caching disabled |
| Metrics / units | Tool-reported TTFT, TPOT, streamed output-chunk ITL, and end-to-end latency in milliseconds. Output and total throughput in tokens per second include prefill time. Total throughput includes input and output tokens. |

| Input / output tokens | Mean TTFT (ms) | Mean TPOT (ms/token) | End-to-end output (tok/s) |
| --- | ---: | ---: | ---: |
| 1,024 / 1,024 | 184.54 | 5.62 | 172.51 |
| 8,192 / 1,024 | 744.42 | 5.24 | 167.65 |

The December 1 historical run of the same recipe on another pair of MI308X
GPUs returned 177.03 and 183.70 end-to-end output tokens/s, respectively.
The CSV reports the December 9 measurements. The historical sample provides
a cross-host check under the same synthetic workload.

Run the benchmark after the health endpoint returns HTTP 200.

```bash
for input_length in 1024 8192; do
  docker exec qwen38-flash-next python3 -m atom.benchmarks.benchmark_serving \
    --backend vllm --base-url http://127.0.0.1:19380 --endpoint /v1/completions \
    --model /models/qwen --tokenizer /models/qwen --dataset-name random \
    --random-input-len "$input_length" --random-output-len 1024 \
    --max-concurrency 1 --num-prompts 10 --num-warmups 1 --seed 0 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99
done
```

## Limitations and troubleshooting

- The reported TTFT includes API and scheduler overhead. The benchmark does
  not measure GPU-only prefill time. TPOT measures the time after the first
  token per subsequent output token. An SSE chunk can contain multiple tokens.
- The readiness, model-list, completions and streaming and non-streaming chat
  checks passed. The arithmetic smoke test checks short text. Vision, tools,
  long-context quality and multi-concurrency behavior were outside this run.
- Verify the selected GPU device permissions, available HBM, and AITER mount
  if initialization fails. The measured run used an identical runtime
  image on both hosts with the external AITER working copy in place.
- Raw per-request results, logs, weights, image layers and overlay files
  remain in the lab's artifact storage.
