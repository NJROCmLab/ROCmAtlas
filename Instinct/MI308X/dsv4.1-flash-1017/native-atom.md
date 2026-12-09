# DeepSeek-V4.1-Flash-1017 — Native ATOM on MI308X

**Configuration:** FP4 expert / FP8 weights · BF16 model dtype and KV cache · FP8 index cache · TP4 · DSpark23

Serve the original DeepSeek-V4.1-Flash-1017 checkpoint on four MI308X GPUs
with native ATOM, TP4 and DSpark23. The optimization files are bundled in the
deployment image; the model weights are mounted separately.

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, 80 active CUs and approximately 192 GiB per GPU |
| Deployment image | `docker.io/rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261204` |
| Docker image ID | `sha256:b396e07b206741530689d6f34458c581acee74a5a3ec0f89e43fdc96a7953275` |
| Registry manifest digest | `sha256:2cf6a7f3c7739eacb3d6b66be39b51f491a8fdab2db919d621706d892bbd8545` |
| Framework | Native ATOM `0.1.10.dev73+ge5b74bc86`; source revision `e5b74bc86f94ef6f2504cb8641b699790baa1d62` |
| Container runtime | ROCm 7.2.4, PyTorch 2.10.0, Python 3.12; retain bundled AITER and dependencies |
| Checkpoint | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017); `DeepseekV41ForCausalLM` / `deepseek_v41`; original FP4 routed-expert and FP8 weight storage, BF16 model dtype |
| Compute/cache | gfx942-compatible fallback kernels; BF16 KV and FP8 index cache; no additional online PTPC conversion |
| Serving | TP4 / DP1, DSpark23, prefix caching disabled |
| Capacity | Context 262144, maximum sequences 256, batch-token limit 12288, memory utilization 0.95 |
| Graph | `FULL`, level 0, capture sizes `[1,2,3,4,5,6,7,8,12,16,24,32]` |
| Historical hardware settings | AUTO performance mode, PTL enabled with `VECTOR,F8`; the deployment script does not change hardware settings |

The exported native-ATOM aggregates do not fully record the historical host
OS/kernel/driver tuple. Check compatibility with the pinned container on the
deployment host. The checkpoint is identified by model name, architecture,
configuration/tokenizer metadata and shard sizes; no upstream revision or
complete weight-content checksum is established by these records.

MI308X has no native MXFP4 arithmetic. FP4 checkpoint storage is distinct from
the compute type selected by the runtime. This is an optimized ATOM runtime,
not an unmodified upstream-default deployment or an all-BF16 checkpoint.

The image retains the measured recipe's MoE/loader paths and environment,
including `ATOM_DSPARK_OUTPUT_PATTERN=1`, `ATOM_USE_TRITON_MOE_A4W4=1` and
`ATOM_DSPARK_FUSED_CTX_KV=1`. Its three Python overrides and GEMM configuration
are already installed. Do not add an online quantization configuration when
reproducing this method.

## Pull the deployment image

The image is available from [Docker Hub](https://hub.docker.com/r/rocmatlas/rocm_atom/tags?name=gfx942-atom-dsv41-1017-20261204).
The earlier image was verified on 2026-12-04. The updated tag sets deployment
defaults and removes machine-specific GPU IDs; its filesystem layers are unchanged.
The registry manifest digest and Docker image ID above identify different objects.

```bash
docker pull rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261204
```

The image uses `/opt/venv/bin/python3` and `/app/ATOM`. Model weights are not
included. The original image and its optimization files were verified on 2026-12-04.

## Start the service

Reserve four idle GPUs and ports 18597/18598. Set `model_dir` to the
checkpoint directory and use the GPU indices assigned to this deployment:

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
image=docker.io/rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261204

docker run -d --name atom-dsv41-1017-native \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt label=disable \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:524288 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" --entrypoint /opt/venv/bin/python3 "$image" \
  -u -m atom.entrypoints.openai_server \
  --model /models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name DeepSeek-V4.1-Flash-1017 \
  --host 127.0.0.1 --server-port 18597 --port 18598 \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --kv-cache-dtype bf16 --index-cache-dtype fp8 \
  --max-model-len 262144 --max-num-batched-tokens 12288 --max-num-seqs 256 \
  --gpu-memory-utilization 0.95 --level 0 --cudagraph-mode FULL \
  --cudagraph-capture-sizes '[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32]' \
  --method dspark --num-speculative-tokens 23 \
  --disable-uvicorn-access-log --timeout-keep-alive 120 --no-enable_prefix_caching
```

Replace `HIP_VISIBLE_DEVICES` with the four reserved GPU indices. Runtime caches
remain inside the container; mount persistent cache directories if needed.

Readiness and a separate functional check:

```bash
docker logs -f atom-dsv41-1017-native
curl --fail http://127.0.0.1:18597/health
curl --fail http://127.0.0.1:18597/v1/models
curl --fail http://127.0.0.1:18597/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25?"}],"temperature":0,"max_tokens":256,"stream":false}'
```

Stop only the container created for this deployment:

```bash
docker stop --timeout 120 atom-dsv41-1017-native
```

## Performance results

The image now includes the deployment defaults; its filesystem layers match
the image used previously. These results are historical measurements, and the
updated image configuration has not been independently GPU-tested.

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | 2026-12-02; native ATOM on 4 × MI308X, TP4 |
| Workload | 20 frozen business requests; actual input lengths 8193–8195 tokens, mean 8194.85 |
| Output length | 1024 tokens; `ignore_eos=True` |
| Concurrency / rounds | C1; three measured rounds |
| Measured requests | 20 per round, 60 total; 60 succeeded |
| Warmups | One excluded warmup before the first round |
| Sampling | Streaming, temperature 0, top-p 1 |
| Prefix cache / seed | Zero cached tokens; no explicit request seed recorded |
| Throughput timing | Output tokens divided by the sum of the three complete request windows |
[native-atom-results.csv](native-atom-results.csv) records the original-weights
configuration measured on 2026-12-02.

| Configuration | Output throughput | Mean / P50 TTFT | Validation |
| --- | ---: | ---: | --- |
| Original weights, six GEMM tuning additions | 223.867 tok/s | 560.701 / 560.845 ms | 60 fixed-length outputs and 20 natural outputs matched the reference within the tested scope |

The result uses C1, three rounds of 20 frozen business requests,
actual prompt lengths 8193–8195, output length 1024, temperature 0, top-p 1,
streaming, and `ignore_eos=True`. One excluded warmup request preceded the
first round. No explicit request seed was recorded. Prefix-cache tokens were
zero. Pooled throughput divides actual completion tokens by the sum of all
three complete request windows, including prefill and response completion;
it is not the inverse of median TPOT. E2E and latency columns use milliseconds.

The original-weights result is one cold-start performance measurement. Its
20-request natural-output check comes from the preceding run of the same
runtime/configuration. Output matching on these samples does not prove general
mathematical equivalence or a new GSM8K result.

### Diagnostic benchmark

For a new random-input diagnostic, after readiness:

```bash
docker exec atom-dsv41-1017-native /opt/venv/bin/python3 \
  -m atom.benchmarks.benchmark_serving \
  --model DeepSeek-V4.1-Flash-1017 --backend vllm \
  --base-url http://127.0.0.1:18597 --endpoint /v1/completions \
  --tokenizer /models/DeepSeek-V4.1-Flash-1017 --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
  --num-prompts 60 --num-warmups 1 --max-concurrency 1 \
  --request-rate inf --ignore-eos --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el
```

This random diagnostic is **not** a reproduction of the frozen business CSV.
Its client and prompt set differ. The frozen business prompts and raw generated
text are not included in this repository; strict reproduction requires the
same externally supplied request set, client, sampling and timing windows.

## Limitations and troubleshooting

- A live compute process or an occupied port must be resolved through resource
  handover. Set `HIP_VISIBLE_DEVICES` to the four reserved GPU indices; the
  deployment command does not stop other workloads or change clocks.
- Context/concurrency settings describe the configured runtime. The CSV only
  validates the measured 8K/C1 workload, not the full configured capacity.
- See [vLLM measurements](vllm.md) for a separate runtime. KV precision,
  speculative budget, container stack and actual prompt-token counts differ;
  do not treat the two CSVs as a controlled framework A/B.

[Back to MI308X](../README.md)
