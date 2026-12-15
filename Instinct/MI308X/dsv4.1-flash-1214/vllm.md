# DeepSeek-V4.1-Flash-1214 — vLLM on MI308X

**Configuration:** FP4 expert / FP8 weights · FP8 KV/index cache · TP4 · DSpark 5/3/1

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Model | [DeepSeek-V4.1-Flash-1214](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214), original FP4 expert / FP8 checkpoint |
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
parsing together. The image includes these serving defaults and the measured runtime.
Context length includes the complete tokenized prompt and output budget.

Reserve four idle devices and select them with `GPU_IDS`. Set `model_dir`
and `cache_dir` for your machine. Set `BIND_HOST` to the host's private
interface address when remote access is required; the default is loopback.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1214
cache_dir=/path/to/cache/dsv41-1214
mkdir -p "$cache_dir"
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214
GPU_IDS=${GPU_IDS:-0,1,2,3}
BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18086}

docker run -d --name dsv41-vllm-tp4-1214 --init --restart unless-stopped \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -v "$cache_dir:/mono-cache" \
  -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1214:ro" \
  --entrypoint /usr/bin/env "$image" -u HIP_VISIBLE_DEVICES \
  vllm serve /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 \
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
docker logs --tail 100 dsv41-vllm-tp4-1214
curl --fail "${API_BASE%/v1}/health"
curl --fail "$API_BASE/models"
curl --fail "$API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"What is 17 plus 25? Reply with only the number."}],"temperature":0,"max_tokens":256,"stream":false,"chat_template_kwargs":{"thinking":false}}'
```

Stop only the container you created with `docker stop dsv41-vllm-tp4-1214`.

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
    "model": "DeepSeek-V4.1-Flash-1214",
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
  "model": "DeepSeek-V4.1-Flash-1214",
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

## Performance results

For the 2026-12-14 Business 8K and PG19 1K measurements on the earlier
image, see the [separate deployment and results](vllm-20261209.md).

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

[Business results (CSV)](vllm-results.csv) cover Flash-1214 only.
The 2026-12-09 closed-loop client replayed 20 frozen business prompts per
round at concurrency 1. The 8,192-token input target produced 8,193–8,195
tokens per request. Each response contained 1,024 tokens. We excluded one
warmup and averaged three rounds, including the per-round P99 values.
Throughput includes queueing, prefill and decoding. The client did not
measure ITL, so those fields are blank.

Requests streamed with thinking disabled, temperature 0, top-p 1, top-k -1
and `ignore_eos=true`. No request seed or arrival rate was set. All prompt
hashes and token counts matched the original cases, with zero cached tokens.
The throughput run checks completion and length, not answer quality.

[Back to MI308X](../README.md)
