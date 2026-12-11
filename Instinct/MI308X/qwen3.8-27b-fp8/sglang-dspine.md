# Qwen3.8-27B-FP8 — SGLang on MI308X

**Configuration:** FP8 weights · TP2 · DSpine with 16-token draft blocks

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 2 × AMD Instinct MI308X, 192 GiB HBM3 each, gfx942, 80 enabled CUs per device, SPX/NPS1, one-hop XGMI |
| Host | Ubuntu 24.04.4 LTS, Linux `6.8.0-149-generic`, amdgpu `7.1.3.31500000`, Docker `29.3.1` |
| Runtime | ROCm `10.0.0`, PyTorch `2.11.0+rocm10.0.0`, SGLang `0.5.23.dev20261115+gcbd4439f3d`, DSpine plugin `0.2.0`, AITER `285579b6211b0da30f35b91a890c29c823597cd1`, Triton `3.8.0+git4cff872c.rocm10.0.0` |
| Image | `sha256:e1188ef29e7ef8bdc86e862f545fe22bfb12c3993829fbcc4c16da37f19ead5f` in the test host's Docker image store |
| Model | [Qwen/Qwen3.8-27B-FP8](https://www.modelscope.cn/Qwen/Qwen3.8-27B-FP8), mounted read-only. An immutable target checkpoint revision and full weight checksum were unavailable. |
| Draft model | [Tencent DSpine B16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16/tree/260a6c23070ca873ff1a5f33b7119ac3f6a245ee), packaged in the image with the ROCm plugin and AITER FP8 tuning data |
| Precision | Block-scaled FP8 target weights and AITER FP8 GEMM, BF16 LM head, FP8 E4M3 FNUZ target KV, BF16 draft KV |
| 128K profile | 131,072 tokens including output, TP2, up to 32 requests, decode graph sizes 1/4/8/16/32, page size 16, 32,768-token prefill chunks, 0.89 static memory fraction, prefix caching disabled |
| Rotary embeddings | The image applies static YaRN factor 4 to the target in both profiles. The 128K label describes the serving context limit. |

## Obtain the deployment image

The image is available on the measurement host under the local tag `qwen38-27b-sglang-fp8-aiter:node2-mi308x-256k`. Export it from that host for deployment on another host. Supply the target checkpoint separately.

```bash
# Run on the measurement host.
docker save -o qwen38-27b-sglang-dspine.tar qwen38-27b-sglang-fp8-aiter:node2-mi308x-256k
# Run on the destination host after copying the archive.
docker load -i qwen38-27b-sglang-dspine.tar
```

## Start the service

Select two allocated MI308X devices on an XGMI-connected pair. Use `amd-smi list` and `/dev/dri/by-path` to identify their render nodes. Pass absolute paths to the render devices and the directory containing `model.safetensors.index.json`.

```bash
export MODEL_DIR=/path/to/Qwen3.8-27B-FP8
export GPU_DEVICE_0=/dev/dri/renderD128
export GPU_DEVICE_1=/dev/dri/renderD136
export CONTAINER_NAME=qwen38-27b-dspine
export API_PORT=18149
```

The image entrypoint mounts the checkpoint at `/checkpoint` and starts `sglang.launch_server`. The API binds to loopback on the serving host.

```bash
docker run -d --pull=never --name "$CONTAINER_NAME" --network host --shm-size 8g \
  --device /dev/kfd --device "$GPU_DEVICE_0" --device "$GPU_DEVICE_1" \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(stat -c %g /dev/kfd)" \
  -e HIP_VISIBLE_DEVICES=0,1 -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  -e SGLANG_USE_AITER_UNIFIED_ATTN=1 \
  --mount "type=bind,source=$MODEL_DIR,target=/checkpoint,readonly" \
  qwen38-27b-sglang-fp8-aiter:node2-mi308x-256k \
  --served-model-name Qwen3.8-27B-FP8 --host 127.0.0.1 --port "$API_PORT" \
  --tp-size 2 --context-length 131072 --max-running-requests 32 \
  --cuda-graph-bs-decode 1 4 8 16 32 \
  --chunked-prefill-size 32768 --max-prefill-tokens 32768 --mem-fraction-static 0.89 \
  --disable-radix-cache --page-size 16 --fp8-gemm-backend aiter --kv-cache-dtype fp8_e4m3 \
  --enable-metrics --attention-backend triton --decode-attention-backend aiter \
  --speculative-attention-mode decode --speculative-algorithm DSPINE \
  --speculative-draft-model-path /bench-draft --speculative-num-draft-tokens 16 \
  --speculative-draft-attention-backend triton --speculative-draft-kv-cache-dtype bf16
```

Wait for `/health` to return HTTP 200, then check the model and submit a small text request.

```bash
curl -fsS "http://127.0.0.1:$API_PORT/health"
curl -fsS "http://127.0.0.1:$API_PORT/v1/models"
curl -fsS "http://127.0.0.1:$API_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B-FP8","messages":[{"role":"user","content":"What is an Instinct accelerator?"}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
```

Use `docker stop "$CONTAINER_NAME"` to shut down the service.

## Performance results

[sglang-dspine-results.csv](sglang-dspine-results.csv) contains the 20 completed 128K-profile measurements, covering 616 requests.

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | 2026-12-11, SGLang with DSpine on 2 × MI308X |
| Dataset / workload | Ordered ShareGPT-derived prompts from the [ROCmAtlas reference matrix](https://github.com/NJROCmLab/ROCmAtlas/blob/dsv41-node1-deploy-20261210/Instinct/MI308X/qwen3.8-flash-next-fp8/native-atom-results.csv). The matrix supplies the workload shapes. Qwen3.8-27B-FP8 uses its own tokenizer. |
| Input / output | Input targets 1,000, 8,000, 32,000 and 128,000. Observed inputs were 940–1,031, 7,595–8,243, 31,255 and 127,901 tokens, respectively. Output budget was 1,024 tokens. |
| Concurrency / parallelism | C1, C4, C8, C16, C32, TP2 |
| Requests / rounds | One measured round per point. At 1K and 8K each point had four times concurrency requests. At 32K and 128K each point had the greater of four or the concurrency. |
| Warmups | One unmeasured request per point after server startup |
| Request rate / seed | Unthrottled up to the concurrency cap, fixed prompt order, no random prompt selection |
| Sampling / cache | Streaming chat, temperature 0, thinking disabled, EOS respected, prefix caching disabled. Zero cached tokens across measured requests. |
| Client | `aiohttp` 3.13.3 over loopback, Python benchmark runner |
| Metrics / units | TTFT measures time from request start to the first content chunk. TPOT divides the generation interval by output tokens after the first token. ITL measures the time between streamed chunks. Round output throughput divides actual output tokens by wall time, including prefill and queueing. Total throughput counts both input and output. Latencies in the CSV are milliseconds. |
| Validation | 616/616 requests returned valid streaming responses with the expected input length and output within budget. Each point has one round. At small sample sizes, p99 describes the measured requests. |

Aggregate end-to-end output throughput in tokens/s is shown below.

| Input / output budget | C1 | C4 | C8 | C16 | C32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1K / 1K | 189.94 | 353.68 | 368.91 | 418.96 | 414.68 |
| 8K / 1K | 74.86 | 115.78 | 123.26 | 128.51 | 130.77 |
| 32K / 1K | 37.09 | 46.68 | 48.51 | 49.61 | 49.04 |
| 128K / 1K | 11.73 | 12.10 | 12.22 | 12.25 | 12.12 |

For the measured workload, run the lab benchmark bundle with `benchmark.py`, `reference-matrix.csv`, `tokenizer-lengths.json` and `datasets/` in the same working directory. The dataset directory contains the ordered `1k.jsonl`, `8k.jsonl`, `32k.jsonl` and `128k.jsonl` corpora. The runner uses port 18149. Use a clean results directory when collecting a new round.

```bash
python3 benchmark.py native --trials 1
```

## Limitations and troubleshooting

- At 128K, mean TTFT rose from 78.21 s at C1 to 1,294.27 s at C32. End-to-end output throughput stayed around 12 tok/s. The 128K profile limits input plus output to 131,072 tokens.
- If initialization fails, confirm the selected devices are idle and connected over XGMI and that the mount supplies the exact FP8 checkpoint format. The DSpine draft attention uses BF16 KV. Keep the FP8 KV option on the target.
- This benchmark covers text chat. Vision, tools and broader quality evaluation were outside its scope.

### Experimental 1M measurements

The experimental 1M YaRN profile used `--context-length 1048576`, `--max-running-requests 8`, decode graphs `1 4 8`, and a bind-mounted `/bench-draft/config.json` with `max_position_embeddings` set to `1048832`. It used the same target YaRN, scheduling, KV formats and cache policy as the 128K profile.

With 1,048,294 actual input tokens and a 256-token budget, 1M C1 and C4 returned 1/1 and 4/4 responses. Each response ended after 31 generated tokens. C1 mean TTFT was 1,840.76 s with 48.20 tok/s after the first token. C4 mean TTFT was 4,601.89 s. Both points measured about 0.01684 end-to-end output tok/s. All five responses missed the same retrieval answer, so the profile failed the retrieval check. The C8 run was stopped before measurement completed.

The full performance measurements for the two completed request groups are listed below.

| Metric | C1 | C4 |
| --- | ---: | ---: |
| Mean TTFT (ms) | 1,840,759.641 | 4,601,893.117 |
| p99 TTFT (ms) | 1,840,759.641 | 7,307,712.650 |
| Mean TPOT (ms/token) | 20.748 | 92,110.102 |
| p99 TPOT (ms/token) | 20.748 | 182,312.569 |
| Mean ITL (ms) | 155.610 | 690,825.767 |
| p99 ITL (ms) | 157.009 | 5,246,770.922 |
| Mean E2E latency (ms) | 1,841,382.081 | 7,365,196.186 |
| p99 E2E latency (ms) | 1,841,382.081 | 7,365,227.611 |
| Output throughput (tok/s) | 0.016835 | 0.016836 |
| Total throughput (tok/s) | 569.313917 | 569.337323 |
