# DeepSeek-V4.1-Flash-1214 — vLLM on MI308X

**Configuration:** FP4 expert / FP8 weights · FP8 KV/index cache · TP4 · DSpark 5/3/1

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Host | Ubuntu 24.04.4, Linux 6.8.0-147-generic, amdgpu 7.1.3.31500000 |
| Container | Ubuntu 22.04.5 |
| Model | [DeepSeek-V4.1-Flash-1214](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214), original FP4 expert / FP8 checkpoint |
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
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214
```

The 2026-12-16 refresh keeps the same tag. Pull it again to update your local copy.
The image includes the serving profiles and 128 compiled FlyDSL artifacts for gfx942
in `/mono-cache`. Leave that directory unmounted. An empty bind mount hides the
bundled files. Additional kernels may still compile during warmup and inference.

To verify the bundled files without using GPUs, run

```bash
docker run --rm --network none --entrypoint sh docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214 -c 'sha256sum -c /opt/dsv41/SHA256SUMS'
```

## Start the complete service

Download the [1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
separately. Set `model_dir` to the directory containing `config.json` and the weights.
Select four idle GPUs. The command uses loopback by default. Mount only one checkpoint
so the entrypoint selects the 1214 profile automatically.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1214
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214
GPU_IDS=${GPU_IDS:-0,1,2,3}
BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18086}

docker run -d --name dsv41-vllm-tp4-1214 --init --restart unless-stopped \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e CUDA_VISIBLE_DEVICES="$GPU_IDS" -e BIND_HOST="$BIND_HOST" -e PORT="$PORT" \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1214:ro" "$image"
```

<details>
<summary>Effective vLLM command for the default profile</summary>

The entrypoint clears `HIP_VISIBLE_DEVICES` and runs this command inside the container.
The 1,048,576-token limit includes both input and output. No second launch is needed.

```bash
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

</details>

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

The first local 1214 service responded on 2026-12-14. Health, model ID,
arithmetic, chart reading and automatic tool calls passed by December 15.
On December 16 we tested the refreshed image with only the checkpoint mounted.
We verified the model ID, context limit and arithmetic response before replay.

| Test setting | Value |
| --- | --- |
| Hardware | 4 × MI308X, TP4, DSpark 5/3/1 |
| Workloads | Business (8,193–8,195 actual input tokens) and PG19 text |
| Client | Closed loop, concurrency 1, streaming, thinking off, zero cached tokens |
| Sampling | Temperature 0 for Business and 0.7 for PG19, top-p 1, top-k -1, `ignore_eos=true` |
| Rounds | One excluded warmup per workload, then 3 × 20 requests per short workload or 3 × 1 for 1M |
| Metrics | Arithmetic mean of three rounds. Throughput includes queueing, prefill and decoding. TTFT ends at the first nonempty streamed token. |

| Workload / date | Input target | Output tokens | Concurrency | Successful requests | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Business · Dec 16 | 8,192 | 1,024 | 1 | 60/60 | 269.729 | 2,428.311 | 623.040 | 3.102 |
| PG19 · Dec 16 | 1,024 | 1,024 | 1 | 60/60 | 244.841 | 489.682 | 182.275 | 3.894 |
| PG19 · Dec 15, before repack | 1,047,552 | 1,024 | 1 | 3/3 | 7.221 | 7,394.757 | 118,505.767 | 30.815 |

[Download all three points (CSV)](vllm-results.csv). The short workloads
matched the original prompt hashes and token counts. CSV P99 values average
the per-round estimates. ITL was unavailable. Fixed-length completions measure
performance only.

Business delivered 258.096, 274.655 and 276.436 output tok/s. The logs show
some Triton compilation during the excluded Business warmup. For context, the Dec 14
local baseline averaged 270.926 tok/s for Business and 242.562 for PG19 1K.
The previously published Dec 15 Business run with PTL `VECTOR,F8` averaged
271.991 output tok/s, 2,448.673 total tok/s, 618.022 ms TTFT and 3.072 ms TPOT.

The Dec 15 PG19 run filled the 1,048,576-token window including output.
TTFT was 118.517, 118.537 and 118.464 seconds. End-to-end times were 123.074,
204.008 and 123.007 seconds. The second request slowed after the first token.
Three requests cannot establish tail latency or long-context retrieval accuracy.

## Local accuracy checks

On Dec 16, before repackaging, we ran the full GSM8K test split twice on the
same four GPUs and weights. Both runs used five examples in a single user
message, thinking off, temperature 0, concurrency 8 and a 1,024-token output
limit. We scored the first response using the last numeric string
(`lm_eval` flexible extraction). No answers were retried or truncated.

| Configuration | Correct / total | Accuracy | Output tok/s across the run |
| --- | ---: | ---: | ---: |
| DSpark 5/3/1 (default) | 1,281 / 1,319 | 97.12% | 419.0 |
| DSpark disabled | 1,279 / 1,319 | 96.97% | 353.6 |

Disabling DSpark fixed three answers and lost five (paired exact McNemar
p = 0.727). We retained DSpark. These throughput figures include startup
compilation during requests and use a different workload from the table above.

We also compared the service's input token IDs with the [DeepSeek reference
encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/encoding).
All 16 cases matched across single-turn, multi-turn, tool definition and tool
result messages with thinking off, Low, High and Max. This checks prompt
formatting only. The [official model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
provides no comparable GSM8K baseline for this protocol.

[Back to MI308X](../README.md)
