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
| Registry digest | `sha256:2a78db4a505b9838275f36a5ce4a20ac730d976735bb2330ba113723699b8e6f` |
| Image ID | `sha256:13b2d4406930ac04f7bf19a80135e67af8985ee3a1f3fd1ce20d554bca3f1219` |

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


On 2026-12-15, DeepSeek-V4.1-Flash-1017 passed the health, model ID,
arithmetic, chart reading and automatic tool-call checks with the image above.

## Known behavior of the pinned image

The image digest in this recipe still drops a generated DSML call when the
request has no `tools` declaration (`tool_choice` defaults to `none`). A
four-MI308X TP4 check on 2026-12-21 used a synthetic 599,073-token Agent
history with a short final tool result. All three no-tools requests returned
empty `content` and no `tool_calls` with `finish_reason=stop`, although raw
generated token IDs contained a DSML tool call. This is a parser behavior;
empty `content` does not mean the model generated no output. Agent clients
that permit further tool use should include the available `tools` and set
`tool_choice=auto` as shown above. The pinned image itself remains affected.

The same check found numerical variation in long-prefix logprobs with prefix
caching disabled: ten identical 58,046-token requests at temperature zero
returned the same text, while the first generated token's probability ranged
from 42.6% to 72.1%. This does not establish a text-output failure or the
cause of the variation. The original 593K/150K incident payloads are not
included here, so these synthetic checks cannot establish that long-context
repetition or multilingual corruption is absent.

## Performance results

The following historical measurements used `gfx942-vllm-dsv41-1017-20261209`. The linked CSV uses the standard result format.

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

[vllm-results.csv](vllm-results.csv) contains all 15 measured points. Request and success counts cover all three rounds; warmups are excluded. At C1, 1K and 8K used 60 requests, 32K and 128K used 6, and 512K and 1M used 3; C8 used 24 and C16 used 48. Business 8K used 60. All requests succeeded. Each round had one warmup batch matching the concurrency. The fixed-count client sends requests in a closed loop without a configured request rate; no seed was recorded.

TTFT, TPOT and end-to-end P99 are calculated by linear interpolation across all measured requests for each point, when at least 20 requests are available. P99 from small samples should be interpreted cautiously. Client-side ITL was not recorded. `server_mean_itl_ms` is calculated from the serving engine's inter-token histogram sum and count for rounds 2 and 3, excluding warmup; it is a server-side metric and uses a different measurement point from client-side ITL. Empty cells identify unavailable measurements.

| Dataset | Input tokens | Output tokens | Concurrency | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| business | 8,192 | 1024 | 1 | 272.83 | 2456.21 | 624.42 | 3.05 |
| PG19 | 1,024 | 1024 | 1 | 233.50 | 467.00 | 185.45 | 4.10 |
| PG19 | 1,024 | 1024 | 8 | 557.33 | 1114.66 | 707.40 | 12.05 |
| PG19 | 1,024 | 1024 | 16 | 789.64 | 1579.28 | 1140.52 | 18.17 |
| PG19 | 8,192 | 1024 | 1 | 212.29 | 1910.63 | 641.09 | 4.08 |
| PG19 | 8,192 | 1024 | 8 | 450.50 | 4054.47 | 2994.47 | 13.07 |
| PG19 | 8,192 | 1024 | 16 | 590.47 | 5314.27 | 5297.32 | 21.05 |
| PG19 | 32,768 | 1024 | 1 | 150.57 | 4968.88 | 2319.29 | 4.38 |
| PG19 | 32,768 | 1024 | 8 | 260.02 | 8580.78 | 10552.14 | 18.75 |
| PG19 | 32,768 | 1024 | 16 | 301.31 | 9943.19 | 19546.28 | 33.01 |
| PG19 | 131,072 | 1024 | 1 | 73.71 | 9509.13 | 9468.50 | 4.32 |
| PG19 | 131,072 | 1024 | 8 | 93.19 | 12021.38 | 42546.87 | 42.54 |
| PG19 | 131,072 | 1024 | 16 | 91.46 | 11798.43 | 84657.00 | 72.55 |
| PG19 | 524,288 | 1024 | 1 | 19.90 | 10210.01 | 46405.40 | 4.94 |
| PG19 | 1,047,552 | 1024 | 1 | 8.20 | 8395.88 | 120073.22 | 4.73 |

The 1,047,552-token input with a 1,024-token output budget reached the configured context limit at C1. All measured responses contained 1,024 output tokens; results reflect text requests.

[Back to MI308X](../README.md)
