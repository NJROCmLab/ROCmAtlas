# DeepSeek-V4.1-Flash-1017 — vLLM on MI308X

**Configuration:** FP4 expert / FP8 weights · FP8 KV/index cache · TP4 · DSpark 5/3/1

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017), original FP4 expert / FP8 checkpoint |
| Image | `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214` |
| Runtime | vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0`, Python 3.12.16, Triton `3.8.0+git669b31ac`, FlyDSL 0.4.2 |
| Parallelism | TP4 |
| Cache | FP8 MLA KV and FP8 indexer KV; prefix caching disabled |
| Speculative decoding | DSpark, 5 draft tokens for batch 1–4, 3 for batch 5–8, 1 for batch 9–16 |
| Context / scheduling | 1,048,576 tokens including output; batch-token limit 12,288; maximum sequences 16 |
| Multimodal | Up to four images per request; automatic and streaming tool calls; reasoning parser |
| Registry digest | `sha256:575687000d0f507f6c256a18a74b398d76e97342a51216028eaa90626e96e952` |
| Image ID | `sha256:095c19deb3ebd00a7870cd024f5a2be5e58674b67d5d340221426985ecd9e576` |

The same image supports [Flash-1017](../dsv4.1-flash-1017/vllm.md) and
[Flash-1214](../dsv4.1-flash-1214/vllm.md). Mount one checkpoint per container.
The explicit launch below keeps the original vLLM interface. With no command
override, the image selects its settings from the single checkpoint mounted
under the documented path. Use different ports, cache directories and GPU
sets for concurrent instances.

## Pull the deployment image

```bash
docker pull rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214
```

## Start the complete service

The deployment command enables a 1,048,576-token context, text, up to four
images per request, DSpark, automatic and streaming tool calls, and reasoning
parsing together. This combination passed functional checks on four MI308X GPUs
on 2026-12-09. The image includes these serving defaults and the measured runtime.
Context length includes the complete tokenized prompt and output budget.

Reserve four idle devices and select them with `GPU_IDS`. Set `model_dir`
and `cache_dir` for your machine. Set `BIND_HOST` to the host's private
interface address when remote access is required; the default is loopback.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
cache_dir=/path/to/cache/dsv41
mkdir -p "$cache_dir"
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214
GPU_IDS=${GPU_IDS:-0,1,2,3}
BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18086}

docker run -d --name dsv41-vllm-tp4 --init --restart unless-stopped \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -v "$cache_dir:/mono-cache" \
  -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" \
  --entrypoint /usr/bin/env "$image" -u HIP_VISIBLE_DEVICES \
  vllm serve /models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name DeepSeek-V4.1-Flash-1017 --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --host "$BIND_HOST" --port "$PORT" --tensor-parallel-size 4 \
  --limit-mm-per-prompt '{"image":4}' \
  --block-size 64 --kv-cache-dtype fp8_ds_mla \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 1048576 --max-num-batched-tokens 12288 --max-num-seqs 16 \
  --no-enable-prefix-caching --enable-prompt-tokens-details \
  --no-enable-extensible-kv-cache --gpu-memory-utilization 0.955 \
  --moe-backend aiter_triton_mxfp4_bf16 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":false,"num_speculative_tokens_per_batch_size":[[1,4,5],[5,8,3],[9,16,1]]}' \
  --monokernel
```

Wait for readiness before sending requests. Set `API_BASE` to the address
used to reach the service if you changed `BIND_HOST` or access it remotely.
`thinking: false` disables thinking for these functional examples.

```bash
export API_BASE="http://127.0.0.1:$PORT/v1"
docker logs --tail 100 dsv41-vllm-tp4
curl --fail "${API_BASE%/v1}/health"
curl --fail "$API_BASE/models"
curl --fail "$API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25? Reply with only the number."}],"temperature":0,"max_tokens":256,"stream":false,"chat_template_kwargs":{"thinking":false}}'
```

Stop only the container you created with `docker stop dsv41-vllm-tp4`.

## Image requests

The following standard-library Python example sends a local image as a base64
data URL, so the server does not need to download it from an external site.
It uses `API_BASE` set above. Model output is forwarded without rewriting.

```bash
python3 - /path/to/image.png <<'PYTHON'
import base64, json, mimetypes, os, pathlib, sys, urllib.request
image = pathlib.Path(sys.argv[1])
mime = mimetypes.guess_type(image.name)[0] or "image/png"
url = "data:" + mime + ";base64," + base64.b64encode(image.read_bytes()).decode()
payload = {
    "model": "DeepSeek-V4.1-Flash-1017",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe the image."},
        {"type": "image_url", "image_url": {"url": url}}
    ]}],
    "max_tokens": 512, "stream": False,
    "chat_template_kwargs": {"thinking": False}
}
base = os.environ.get("API_BASE", "http://127.0.0.1:18086/v1").rstrip("/")
request = urllib.request.Request(base + "/chat/completions",
    data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=180) as response:
    print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
PYTHON
```

`image_url.url` also accepts an HTTP(S) image URL reachable from the serving
container. Up to four image content items may be included in one request.
Use `stream: true` for SSE streaming and retain the same image content format.
DSpark uses real block verification with adaptive verification disabled on
this tested ROCm path. Image support does not require disabling DSpark here.

## Tool calls

The complete-service command enables automatic tool selection with the
`deepseek_v41` tool parser. The server returns structured `tool_calls`; the
application executes the selected function and sends its result back in a
`role: tool` message carrying the matching `tool_call_id`.

```bash
curl --fail "$API_BASE/chat/completions" \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "model": "DeepSeek-V4.1-Flash-1017",
  "messages": [{"role": "user", "content": "Use multiply to compute 23 times 47."}],
  "tools": [{"type": "function", "function": {
    "name": "multiply", "description": "Multiply two integers.",
    "parameters": {"type": "object", "properties": {
      "a": {"type": "integer"}, "b": {"type": "integer"}
    }, "required": ["a", "b"]}
  }}],
  "tool_choice": "auto", "temperature": 0, "max_tokens": 512,
  "chat_template_kwargs": {"thinking": false}
}
JSON
```

The same request may combine image content items and `tools`. Tool-call
streaming uses `stream: true`; collect the argument deltas before parsing the
function's JSON arguments. For thinking mode, set `thinking: true`; the
reasoning parser separates reasoning from the final answer.

Functional checks covered distinct OCR images, four images in one request,
a street-scene photograph, SSE image output, automatic and streaming tool
calls, and an image-to-tool round trip with a locally executed multiplication.


## Shared image verification

On 2026-12-15 we ran the same Business test on the same four MI308X GPUs,
one model at a time, with the shared image. Both checkpoints passed the health,
model ID, arithmetic, chart reading and automatic tool-call checks.

| Checkpoint | Requests | Output tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1017 | 60/60 | 207.360 | 834.621 | 4.007 |
| 1214 | 60/60 | 210.104 | 835.829 | 3.944 |

These results describe this host. The published 272.827 tok/s for 1017
came from a different host on 2026-12-09.
During samples above 90% GPU activity, mean GPU clock speed was about
1,406 MHz for both local runs and 1,831 MHz in the historical run.
The other four GPUs were serving separate requests during the 1214 run.
The small throughput difference does not establish a model-level speedup.

## Performance results

The following historical measurements used `gfx942-vllm-dsv41-1017-20261209`. The linked CSV is unchanged.

| Test setting | Value |
| --- | --- |
| Date / runtime | 2026-12-09; vLLM on 4 × MI308X, TP4 |
| Workload | PG19 text and a 20-request business prompt set; image and tool capability enabled |
| Input / output | PG19: 1K, 8K, 32K, 128K, 512K and 1,047,552 input tokens; business: 8K requested, 8193–8195 actual; 1024 output tokens |
| Concurrency | C1, C8, C16 for 1K–128K PG19; C1 for 512K, 1,047,552 and business 8K |
| Rounds / requests | Three rounds per point, 15 points and 486 successful requests in total; one excluded warmup batch per point |
| Sampling | Streaming, thinking disabled, top-p 1, top-k -1, `ignore_eos=true`; temperature 0.7 for PG19 and 0 for business |
| Prefix cache | Disabled; zero cached tokens |
| Metrics | Throughput and mean latencies are arithmetic means of the three rounds; throughput includes prefill, queuing and completion |

[vllm-results.csv](vllm-results.csv) contains all 15 measured points. Request and success counts cover all three rounds; warmups are excluded. The fixed-count client sends requests in a closed loop without a configured request rate; no seed was recorded.

TTFT, TPOT and end-to-end P99 are calculated by linear interpolation across all measured requests for each point, when at least 20 requests are available. P99 from small samples should be interpreted cautiously. Client-side ITL was not recorded. `server_mean_itl_ms` is calculated from the serving engine's inter-token histogram sum and count for rounds 2 and 3, excluding warmup; it is a server-side metric and uses a different measurement point from client-side ITL. Empty cells identify unavailable measurements.

| Dataset | Input tokens | Output tokens | Concurrency | Mean output throughput | Mean TTFT | Mean TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Business | 8,192 | 1024 | 1 | 272.827 tok/s | 624.424 ms | 3.052 ms |
| PG19 | 1,024 | 1024 | 1 | 233.502 tok/s | 185.454 ms | 4.100 ms |
| PG19 | 1,024 | 1024 | 8 | 557.331 tok/s | 707.398 ms | 12.054 ms |
| PG19 | 1,024 | 1024 | 16 | 789.641 tok/s | 1140.519 ms | 18.168 ms |
| PG19 | 8,192 | 1024 | 1 | 212.292 tok/s | 641.090 ms | 4.081 ms |
| PG19 | 8,192 | 1024 | 8 | 450.496 tok/s | 2994.470 ms | 13.074 ms |
| PG19 | 8,192 | 1024 | 16 | 590.475 tok/s | 5297.317 ms | 21.049 ms |
| PG19 | 32,768 | 1024 | 1 | 150.572 tok/s | 2319.289 ms | 4.376 ms |
| PG19 | 32,768 | 1024 | 8 | 260.024 tok/s | 10552.144 ms | 18.748 ms |
| PG19 | 32,768 | 1024 | 16 | 301.309 tok/s | 19546.283 ms | 33.011 ms |
| PG19 | 131,072 | 1024 | 1 | 73.714 tok/s | 9468.503 ms | 4.316 ms |
| PG19 | 131,072 | 1024 | 8 | 93.189 tok/s | 42546.870 ms | 42.536 ms |
| PG19 | 131,072 | 1024 | 16 | 91.461 tok/s | 84656.997 ms | 72.548 ms |
| PG19 | 524,288 | 1024 | 1 | 19.903 tok/s | 46405.400 ms | 4.936 ms |
| PG19 | 1,047,552 | 1024 | 1 | 8.199 tok/s | 120073.220 ms | 4.733 ms |

The 1,047,552-token input with a 1,024-token output budget reached the configured context limit at C1. All measured responses contained 1,024 output tokens; results reflect text requests.

[Back to MI308X](../README.md)
