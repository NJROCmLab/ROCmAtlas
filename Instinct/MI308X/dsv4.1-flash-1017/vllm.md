# DeepSeek-V4.1-Flash-1017 — vLLM on MI308X

**Configuration:** FP4 expert / FP8 weights · FP8 KV/index cache · TP4 · DSpark 5/3/1

This page records a four-MI308X vLLM deployment and its measured performance.
It is a separate runtime from [native ATOM](native-atom.md), not a
vLLM-with-ATOM-plugin result.

## Historical clean-run environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, TP4 |
| vLLM distribution | `0.34.0+rocm100`; imported module reports `0.34.0` |
| Container | Image `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-1017-20261204`; Docker ID `sha256:38a298fa0f18512c4806d3b0afb64c872588378b5f988e1edc4e1da40d493a20` |
| Container stack | PyTorch `2.13.0+rocm10.0.0`; `torch.version.hip=7.15.26333` |
| Recorded host kernel | Linux `6.8.0-147-generic`, x86_64; host distribution/driver not fully recorded in the exported result table |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017); original checkpoint, FP4 expert / FP8 weight storage |
| MoE | `aiter_triton_mxfp4_bf16` |
| Cache | `fp8_ds_mla` KV and FP8 indexer KV |
| Speculation | DSpark5, greedy draft, block rejection, adaptive verification disabled |
| Scheduling | Maximum model length 532480, batch-token limit 8192, maximum sequences 16 |
| Graph | `FULL_DECODE_ONLY`, request capture sizes `[1,2,4,8,16]` |
| Other | Prefix/extensible KV caching disabled; Engram CPU offload; `VLLM_MOE_SKIP_PADDING=1`; Mono enabled unless explicitly marked OFF |

Registry manifest digest: `sha256:f5cb63155fc4e91402ee49388a602100a12d88e2db5cc96cfca65d62df867f66`.
The image contains the measured vLLM runtime and Mono implementation; model
weights must be mounted separately. The clean ON/OFF measurements used this
runtime before publication. The updated tag sets deployment defaults and has
the same filesystem layers as that runtime.
No immutable upstream model revision or full weight-content checksum is
established by these measurements; do not assume a different checkpoint with
the same serving name is equivalent.

## Pull the deployment image

```bash
docker pull docker.io/cubeforge/rocm_vllm:gfx942-vllm-dsv41-1017-1m-20261209
```

<a id="start-an-image-capable-service"></a>

## Start the complete service

The deployment command enables a 1,048,576-token context, text, up to four
images per request, DSpark, automatic and streaming tool calls, and reasoning
parsing together. This combination passed functional checks on four MI308X GPUs
on 2026-12-09. The image includes these serving defaults and the measured runtime.
Context length includes the complete tokenized prompt and output budget.

Reserve four idle devices and select them with `GPU_IDS`. Set `model_dir`
and `cache_dir` for your machine. Set `BIND_HOST` to the host's private
interface address when remote access is required; the default is loopback.
The historical text-only throughput table below describes a different
configuration and does not establish multimodal-request performance.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
cache_dir=/path/to/cache/dsv41
mkdir -p "$cache_dir"
image=docker.io/cubeforge/rocm_vllm:gfx942-vllm-dsv41-1017-1m-20261209
GPU_IDS=${GPU_IDS:-0,1,2,3}
BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18086}

docker run -d --name dsv41-vllm-tp4 --init --restart unless-stopped \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 \
  -e NCCL_IB_DISABLE=1 -e HF_HUB_OFFLINE=1 -e ARCH=gfx942 \
  -e FLYDSL_RUNTIME_ENABLE_CACHE=1 -e FLYDSL_RUNTIME_CACHE_DIR=/mono-cache \
  -v "$cache_dir:/mono-cache" \
  -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_FP4BMM=0 \
  -e VLLM_MOE_SKIP_PADDING=1 -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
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
These are bounded functionality checks, not a general visual-quality or
multimodal throughput benchmark.

## Historical clean-run performance results

The image includes deployment defaults and retains the measured runtime
filesystem. The table below contains historical text-only measurements. The
2026-12-08 image/tool functional checks are separate from those measurements.

| Test setting | Value |
| --- | --- |
| Measurement dates / runtime | 2026-12-03–04; vLLM on 4 × MI308X, TP4 |
| Workload | 20 frozen business/source tasks; 8192 requested input tokens, actual 8219–8221 |
| Output budget | 4096 tokens; EOS and stop handling enabled |
| Configurations | Mono ON and OFF; nine measured rounds per configuration and concurrency |
| Concurrency | 1, 8, 16 |
| Measured requests per configuration | C1: 180; C8: 576; C16: 1152; all 3816 requests across both configurations succeeded |
| Sampling | Streaming, temperature 0, top-p 1 |
| Prefix cache / seed | Zero cached tokens; no explicit request seed recorded |
| Warmups / request rate | Not recorded in the published results |
| Throughput timing | Output tokens over the complete closed-loop request window |
[vllm-results.csv](vllm-results.csv) contains six measured configuration
points from clean Mono ON/OFF runs.
All latencies are milliseconds; output throughput counts completion tokens
only, over the complete closed-loop request window.

| Group | Dates | Workload and coverage |
| --- | --- | --- |
| `277-clean-mono-on/off` | 2026-12-03–04 | 8K requested input; 4K output budget; C1/C8/C16; nine rounds per arm/point; 3816 successful requests |

Both arms use 20 frozen business/source tasks, temperature 0, top-p 1,
streaming, and normal EOS/stop handling (`ignore_eos=False`). Output budgets
are ceilings, not guaranteed completion lengths. Actual API prompt counts are
8219–8221. No explicit request seed was recorded.
The full-window metric includes prefill, scheduling, queuing and response
completion; the inverse of TPOT is a separate per-request quantity.

The matched clean Mono comparison changed only `--monokernel`:

| C | Mono ON | Mono OFF | ON/OFF change |
| ---: | ---: | ---: | ---: |
| 1 | 268.677 tok/s | 137.816 tok/s | +94.95% |
| 8 | 408.570 tok/s | 390.950 tok/s | +4.51% |
| 16 | 517.775 tok/s | 502.391 tok/s | +3.06% |

The gfx942 whole-layer Mono path is eligible at selected graph sizes up to
42 rows. Recorded eligible dispatch coverage was C1 100%, C8 55.07%, and
C16 5.19%. Larger buckets fall back to the ordinary path. This helps explain
why the Mono gain declines with concurrency; it does not prove that Mono
coverage alone causes high-concurrency saturation.

## Historical clean-run validation and limitations

- Clean A/B contained 3816 successful, nonempty responses. Cached tokens were
  zero in both arms. Successful HTTP/SSE delivery does not establish paired
  GSM8K or full business/source quality acceptance.
- Clean A/B covers an 8K requested input and a 4K output budget at C1, C8 and
  C16. The result does not establish performance outside those conditions.
- No independently measured aggregate pure-decode throughput is reported.
  Clean A/B E2E percentiles in the CSV are recomputed from the retained
  per-request E2E values, using linear percentile interpolation.
- Native ATOM uses a different container stack, BF16 KV, DSpark23 and actual
  prompt lengths 8193–8195. Cross-framework differences are confounded by these
  settings and are not a controlled ATOM-versus-vLLM comparison.
- The frozen business prompt set, raw answers, profiler traces and image
  archives remain outside this repository. Strict reruns require the same
  request set, client and full-window scoring method.

## Full-service 1M context update — 2026-12-09

Current image: `docker.io/cubeforge/rocm_vllm:gfx942-vllm-dsv41-1017-1m-20261209`.
Registry manifest digest: `sha256:d07efbf7edfafebff07c1d08cdc066ae5acc25234d85c880eca0ecfbb032da2b`.
Docker image ID: `sha256:5cae4fdcb2334610d5ecd2ff357e61bb7293f669dec35ef04676d2c8b23c3c5d`.
The checkpoint and dependency stack remain the same as recorded above.
The current test used 80-CU MI308X devices reporting 196592 MB VRAM per card,
Python 3.12.16, Triton 3.8.0+git669b31ac, and FlyDSL 0.4.2.
This update uses maximum context 1048576, batch-token limit 12288, maximum
sequences 16, GPU memory utilization 0.955, and all four image slots.
The native runtime source is unchanged. DSpark uses five draft tokens for
batches 1–4, three for batches 5–8, and one for batches 9–16. All drafts
undergo actual target verification; adaptive verification remains disabled.

Cold compilation can take several minutes. Keep the cache volume writable
and wait for readiness; the startup timeout is 3600 seconds. The measured KV
pool is 1,402,189 logical tokens, approximately 1.34 full-context
requests by the engine's capacity estimate. Only **one near-1M request at a
time** was validated. `max-num-seqs=16` does not mean sixteen simultaneous
1M prompts. A different memory footprint may fail the startup capacity gate;
do not bypass that gate or silently truncate prompts.

### Matched current-host measurements

All runs used four MI308X GPUs, TP4, the same original checkpoint, image/tool
capability, frozen source-code prompts, sampling and streaming client.
Each scenario ran three measured rounds after excluded warmup: 32K→1 and
128K→2048 at C1 used two requests per round; 128K→4096 at C8 used eight.
Inputs were exactly 32768 or 131072 API tokens, with zero cached tokens.
Temperature was 0, top-p 1, top-k -1, `ignore_eos=true`, with no explicit
request seed. Prefix and extensible KV caches were disabled.

The client compatibility change only accepts either `reasoning_content` or
`reasoning` in SSE deltas. The recorded `thinking_mode: chat` field is ignored
by this tokenizer, so these measurements include thinking output. Fixed output
budgets often finish before a final answer: throughput success does **not**
establish business-answer correctness.

| Configuration | Input/output/concurrency | Output tok/s | TTFT P50 s | TPOT P50 ms | Successful requests |
| --- | --- | ---: | ---: | ---: | ---: |
| 512K full-service baseline | prefill-32k-c1 | 0.41 | 2.452 | — | 6/6 |
| Selected 1M full service | prefill-32k-c1 | 0.43 | 2.291 | — | 6/6 |
| 512K full-service baseline | 128k-2048-c1 | 110.61 | 10.237 | 4.040 | 6/6 |
| Selected 1M full service | 128k-2048-c1 | 117.40 | 9.408 | 4.000 | 6/6 |
| 512K full-service baseline | 128k-4096-c8 | 203.56 | 46.897 | 27.223 | 24/24 |
| Selected 1M full service | 128k-4096-c8 | 264.46 | 42.358 | 18.712 | 24/24 |

Output throughput above is completion tokens divided by summed measured round
wall time, including prefill and queue time. TTFT is the first nonempty content
or reasoning delta; TPOT is each request's average interval after that first
delta. Neither is an isolated GPU kernel measurement. The 32K→1 point measures
end-to-end input processing, not pure GPU prefill.

[vllm-1m-results.csv](vllm-1m-results.csv) contains only the selected 1M
configuration. Each field is the arithmetic mean of the three native per-round
metrics, so its throughput can differ slightly from the summed-window table.
The client did not emit ITL metrics, and did not emit per-round p99 for the
two/eight-request long-context rounds; those fields remain blank. Native p99
values are retained for the twenty-request short-context rounds. TPOT is blank
for the one-output-token scenario.
All 36 requests in the three long-context scenarios succeeded. The image was
then independently started without a source-file bind and passed the functional checks plus a
separate warmup and measured C8 reproduction round.

### Short-context regression check

The CSV also includes 8K→1024 C1 on the final packaged image: three rounds of
20 frozen business/source tasks, actual inputs 8219–8221 tokens, excluded
warmup, `ignore_eos=true`, thinking enabled and zero cached tokens.
All 60 requests succeeded. Full-window output throughput was
232.590 tok/s, an observed -0.41% change against the 2026-12-08 complete 512K service's historical 233.548 tok/s.
TTFT P50 was 612.570 ms, compared with historical
675.174 ms. TPOT P50 was 3.7156 ms/token versus historical
3.6142 ms/token, an observed +2.81% increase. This is a historical same-host
reference, not a contemporary paired
A/B test or evidence that short-context throughput is unchanged.

### Correctness and the 1M boundary

An actual **1048320-token input**, with a 256-token output budget, fits the
native 1048576-token limit. Three independent random codes buried near 10%,
50% and 90% of the prompt were correctly retrieved. The final packaged image
returned 41 output tokens, `finish_reason=stop`, zero cached tokens and a complete SSE response; observed TTFT was
123.000 seconds. This is one boundary observation, not
a repeated 1M throughput result or a general long-reasoning accuracy score.

Eight distinct approximately 133K-token documents also passed an independent
concurrent evidence check: all three codes and complete associated passages
were correct for every document, with no cross-request code leakage.
All eight generation windows overlapped for 12.330 seconds. These generated
evidence fixtures test correctness under concurrent decode, not production
throughput. Separate checks covered C8/C16 arithmetic, distinct/four-image
OCR, a photograph, image SSE, automatic/streaming tools, and image/tool loops.

### Node2 historical reference

The 2026-12-08 node2 four-MI308X standalone record reports 116.49 output tok/s
for 128K→2048 C1 (three rounds, 36 requests) and 269.17 tok/s for 128K→4096 C8
(one round, eight requests). Its C8 TTFT P50 was 44.545 seconds.
It used text-only serving, maximum context 140288, batch-token limit 8448,
maximum sequences 32, dynamic drafts, adaptive verification, an FP8 draft head
and a different 64-row Mono implementation. It is a historical reference,
not a matched A/B baseline for this complete 1M service. Eight-GPU P/D records
are excluded from the four-GPU comparison.

A rejected 12K-batch attempt at memory utilization 0.95 had only 2.19 GiB of
KV capacity against the engine's 2.46 GiB minimum and was rolled back. The
0.955 configuration passed capacity and actual 1M checks with images enabled.
No model weights were substituted, no acceptance rate was forced, and target
verification was not skipped. Customer SLO/order acceptance remains separate
from these functional and performance observations.

Raw requests, per-round reports, metrics and configuration receipts remain in
the authorized local 2026-12-09 long-context campaign archive.

[Back to MI308X](../README.md)
