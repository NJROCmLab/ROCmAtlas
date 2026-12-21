# Qwen3.8-Flash-Next-FP8 — Native ATOM on MI308X

**Configuration:** FP8 weights · BF16 KV cache · TP2/EP2 · MTP3

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 2 × AMD Instinct MI308X, 192 GiB HBM each, gfx942 with 80 enabled CUs, SPX/NPS1, one-hop XGMI, same host NUMA node |
| Software | Ubuntu 24.04.4 LTS, Linux `6.8.0-149-generic`, amdgpu `7.1.3.31500000`, ROCm 7.2.4, PyTorch `2.10.0+rocm7.2.4.git3d3aa833`, native ATOM `0.1.11.dev79+gcccc96a03` |
| Docker Hub image | `docker.io/rocmatlas/rocm_atom:gfx942-atom-qwen38-flash-next-fp8-20261209` |
| Docker image ID (config digest) | `sha256:c77f1ab449daf06ad38ef49893b4e2d5cb4d4f12d4a8cd18133379c1558ac074` |
| Docker Hub manifest digest | `sha256:3eb9a156d23bad7e3920a46636a919f6294de1f90ff02cdb4b3621b793daef2f` |
| Model | [Qwen/Qwen3.8-Flash-Next-FP8](https://modelscope.cn/models/Qwen/Qwen3.8-Flash-Next-FP8), 131 Safetensors shards totaling 185.52 GB. The immutable model revision and full weight checksum are unavailable. Mount the checkpoint read-only at `/models/qwen`. |
| Precision | FP8 weights with 128 × 128 blocks, dynamic activation quantization on eligible paths, gfx942 E4M3 FNUZ and BF16 output in the AITER MoE path, BF16 KV cache |
| Parallelism and decode | TP2/EP2, DP1, PP1, MTP3, classic GDN verification (`ATOM_ENABLE_REPLAYSSM=0`) |
| Native profile | 131,072 context tokens including output, 32 maximum sequences |
| YaRN profile | 1,048,576 context tokens including output, 8 maximum sequences, static YaRN factor 4 |
| Shared scheduling | 8,192 maximum batched tokens, 0.90 GPU memory utilization, prefix caching disabled |
| AITER and CK | AITER `9f3cba25ee1117e8152112e46b8984d94c90b676`, CK `f93c029e09f67c983696eecac8e0e0350f3dbb54`, gfx942 JIT modules included in the image |

The n-gram table uses about 47.7 GiB of page-locked host memory across the two
ranks. The image includes the measured AITER runtime, the benchmark clients
and the QSA patch that enables the existing FlyDSL path for eligible single
cold prefill chunks of at least 4,096 tokens. Supply the checkpoint separately.

| File included in the image | SHA-256 |
| --- | --- |
| ATOM long-prefill QSA module `/opt/venv/lib/python3.12/site-packages/atom/model_ops/attentions/qwen4_exp_attn.py` | `b8865c246b8ada59578f78a0feb5c7024d41e5258f87bf032b1e40dae9b75f2d` |
| AITER QSA dispatch `/app/aiter-test/aiter/ops/qsa.py` | `3d03a00ffb499cdc421d44b50926b33c6ce4ff6a1f22b7808bfe161ef1145d97` |
| Composable Kernel MoE SiLU header `/app/aiter-test/3rdparty/composable_kernel/include/ck/tensor_operation/gpu/element/moe_silu.hpp` | `bb98757b317f987ae4dd57d04b865ac1a42757e953eebb381f8e7b43239d84e7` |

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_atom:gfx942-atom-qwen38-flash-next-fp8-20261209
```

## Start the service

Use `amd-smi list` and `/dev/dri/by-path/*-render` to choose two allocated
MI308X render devices. Replace the example PCI addresses and paths for your
host. Use the default `native` profile for up to 131,072 tokens or set
`CONTEXT_PROFILE=yarn` before running the following block for 1M context.
The YaRN profile uses the [Qwen model card's RoPE settings](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8#best-practices).
Stop and remove the named container before switching profiles under the
same name.

```bash
export MODEL_DIR=/path/to/Qwen3.8-Flash-Next-FP8
export GPU_DEVICE_0=$(readlink -f /dev/dri/by-path/pci-0000:45:00.0-render)
export GPU_DEVICE_1=$(readlink -f /dev/dri/by-path/pci-0000:4a:00.0-render)
export RESULTS_DIR="$HOME/qwen38-results"
export CONTAINER_NAME=qwen38-flash-next API_PORT=19381
mkdir -p "$RESULTS_DIR"

case "${CONTEXT_PROFILE:-native}" in
  native) context=(--max-model-len 131072 --max-num-seqs 32) ;;
  yarn)
    context=(--max-model-len 1048576 --max-num-seqs 8 --hf-overrides
      '{"max_position_embeddings":1048576,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144}}')
    ;;
  *) printf 'CONTEXT_PROFILE must be native or yarn.\n' >&2; exit 2 ;;
esac

docker run -d --name "$CONTAINER_NAME" \
  --device /dev/kfd --device "$GPU_DEVICE_0" --device "$GPU_DEVICE_1" \
  --group-add video --ipc=host --network bridge \
  --publish "127.0.0.1:$API_PORT:$API_PORT" \
  -e CUDA_VISIBLE_DEVICES=0,1 \
  --mount "type=bind,source=$MODEL_DIR,target=/models/qwen,readonly" \
  --mount "type=bind,source=$RESULTS_DIR,target=/results" \
  --log-opt max-size=50m --log-opt max-file=3 \
  --entrypoint python3 docker.io/rocmatlas/rocm_atom:gfx942-atom-qwen38-flash-next-fp8-20261209 -m atom.entrypoints.openai_server \
  --model /models/qwen --trust-remote-code -tp 2 --enable-expert-parallel \
  "${context[@]}" --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching \
  --server-port "$API_PORT" --port 30152 --method mtp --num-speculative-tokens 3 \
  --torch-profiler-dir /results/profile
```

```bash
docker logs --tail 50 "$CONTAINER_NAME"
curl --fail "http://127.0.0.1:$API_PORT/health"
curl --fail "http://127.0.0.1:$API_PORT/v1/models"
curl --fail "http://127.0.0.1:$API_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"/models/qwen","messages":[{"role":"user","content":"What is 17 + 25? Reply with only the number."}],"temperature":0,"max_tokens":48,"chat_template_kwargs":{"enable_thinking":false}}'
```

Wait for loading and graph capture to finish before checking health. The
arithmetic check should return 42. To shut down the service, run
`docker stop "$CONTAINER_NAME"`.

## Performance results

[native-atom-results.csv](native-atom-results.csv) contains 23 measured
points in the [benchmark results format](../../../BENCHMARK_RESULTS_FORMAT.md).
The workload targets come from the
[Qwen4-35B-A3B-FP8 scenario matrix](../qwen4-35b-a3b-fp8/vllm-results.csv).
These points measure Qwen3.8-Flash-Next with its own tokenizer, model and
parallelism. The matrix was measured on the lab runtime before packaging.
The packaged image subsequently passed four 8K requests at C1 and
a 1M retrieval check at C1.

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | 2026-12-09, two MI308X GPUs, native ATOM `0.1.11.dev79+gcccc96a03` |
| Dataset / workload | Same ordered ShareGPT-derived prompts as the reference for 1K through 128K. The 1M points repeat the reference's long-context retrieval prompt. |
| Native input / output | Targets 1K, 8K, 32K and 128K, output budget 1,024. Actual input lengths were 940–1,031, 7,595–8,243, 31,255 and 127,901 tokens. |
| YaRN input / output | Target 1,048,305, actual 1,048,298 input tokens, output budget 256. All measured replies ended at 22 tokens. |
| Concurrency / parallelism | Native C1, C4, C8, C16, C32. YaRN C1, C4, C8. TP2/EP2 and MTP3 for both profiles. |
| Requests / rounds | Native three rounds per point, 1,848 successful requests. Each round used 4× concurrency at 1K/8K and `max(4, concurrency)` at 32K/128K. YaRN one round per point with requests equal to concurrency, 13 successful requests. |
| Warmups | One initial streaming probe and one unmeasured warmup per round. |
| Request rate / seed | Unthrottled arrivals up to the concurrency cap. Fixed prompt order, with no random prompt selection or shuffle. |
| Sampling / cache | Streaming chat, temperature 0, thinking disabled, EOS respected, no prefix caching. |
| Metrics / units | TTFT, TPOT, streamed chunk ITL and end-to-end latency in milliseconds. Output and total throughput are aggregate tokens/s, including prefill and queueing. Total throughput counts both input and output. Native rows use arithmetic means of the three tool-reported values, including p99 fields. |
| Validation | All requests completed. All 13 YaRN responses matched the three expected retrieval answers. |

| Scenario | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms/token) |
| --- | ---: | ---: | ---: | ---: |
| 1K / 1K, C1 | 213.94 | 421.82 | 225.12 | 4.46 |
| 1K / 1K, C32 | 1483.03 | 3003.16 | 675.72 | 18.98 |
| 8K / 1K, C1 | 161.40 | 1717.78 | 744.71 | 5.13 |
| 32K / 1K, C1 | 120.19 | 3788.62 | 2741.11 | 5.65 |
| 128K / 1K, C1 | 63.28 | 7966.61 | 11343.75 | 4.73 |
| 1M / 256, C1 | 0.18 | 8474.59 | 123524.68 | 8.36 |
| 1M / 256, C4 | 0.18 | 8575.94 | 396870.89 | 4383.26 |
| 1M / 256, C8 | 0.18 | 8628.50 | 637196.58 | 5103.13 |

At 1K / 1K, C1, the mean per-request Decode rate after the first token was
224.93 tok/s. This metric uses each response's generation interval. The CSV
output throughput is the benchmark client's end-to-end rate.

To reproduce the published scope, place the reference corpora in
`$RESULTS_DIR/datasets` as `1k.jsonl`, `8k.jsonl`, `32k.jsonl` and
`128k.jsonl`. Preserve the prompt order. Each JSONL row has a string
`prompt` and an integer `output_tokens` set to 1,024. The YaRN run uses
one `1m-single.jsonl` row with an output budget of 256 and `1m-meta.json`
containing the three strings in `expected_descriptions`. The prompt corpora
are held in the lab benchmark artifacts.

```bash
docker exec -e "API_PORT=$API_PORT" "$CONTAINER_NAME" python3 /opt/rocmatlas/benchmarks/run_matrix.py
```

After switching the service to the YaRN profile and checking readiness, run:

```bash
docker exec -e "API_PORT=$API_PORT" "$CONTAINER_NAME" python3 /opt/rocmatlas/benchmarks/run_yarn.py
```

## Limitations and troubleshooting

- TTFT includes prefill, API overhead and any scheduler wait. ITL measures
  the gaps between streamed chunks, which can carry multiple tokens.
- The 32K and 128K points use fewer requests per round than the reference at
  C4 and above. The 1M points use one measured round per concurrency and a
  single repeated retrieval prompt. Their p99 values describe that small
  sample. At higher 1M concurrency, overlapping prefill can stall ongoing
  decode and inflate TPOT.
- The tokenizer may print its original 262,144-token maximum during the
  1M run. Check the engine's effective context and the actual input length in
  the benchmark output.
- For initialization failures, check the selected render devices, available
  HBM and host memory, and confirm the image ID and the mounted checkpoint.
- Vision, tool calling and broad long-context quality were outside this
  benchmark. Raw results, logs and weights remain in the lab artifacts.
