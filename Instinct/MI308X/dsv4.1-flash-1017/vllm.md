# DeepSeek-V4.1-Flash-1017 — vLLM on MI308X

**Configuration:** FP4 experts / FP8 weights · FP8 MLA and indexer KV caches · TP4 · DSpark 5/3/1

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Host OS / kernel | Ubuntu 24.04.4 LTS / `6.8.0-149-generic` on the measured node2 host |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017), original FP4 expert / FP8 checkpoint; weights are mounted separately |
| Image | `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261222` |
| Registry manifest digest | `sha256:c5fde15782d6950d2be2cfa469ae1b535521ac3bf8b178afa4d2b861427c632c` |
| Published image config ID | `sha256:d67251a7d39ab4ba29afbcedc1b00e90ba9269f14c9c39a9ceab3d3e9c643c82` |
| Runtime | vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0`, Python 3.12.16 |
| Model revision | Full immutable weight hash was not available for this local checkpoint; mount the exact DeepSeek-V4.1-Flash-1017 release |
| Parallelism | TP4 on four MI308X GPUs |
| Context / scheduling | Maximum 1,048,576 tokens including output; maximum 12,288 batch tokens and 16 sequences |
| Cache | FP8 MLA and indexer KV caches; prefix caching disabled in the deployment command |
| Speculative decoding | DSpark: five draft tokens at batch 1–4, three at 5–8 and one at 9–16 |

The image includes the sparse indexer prefill TopK tie fix and the DeepSeek V4.1 parser fix. It needs no runtime patch mount or source installation.

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261222
```

## Start the complete service

Set the model and cache paths for your host. Choose four idle MI308X devices with `GPU_IDS`. The default host binding is loopback; set `BIND_HOST` to a private interface address if remote clients need access.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
cache_dir=/path/to/cache/dsv41
results_dir=/path/to/results/dsv41
mkdir -p "$cache_dir" "$results_dir"
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261222
GPU_IDS=${GPU_IDS:-0,1,2,3}
BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18086}

docker run -d --name dsv41-vllm-tp4 --init --restart unless-stopped \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -v "$cache_dir:/mono-cache" \
  -v "$results_dir:/data/results" \
  -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  -e VLLM_ROCM_USE_AITER_FP4BMM=0 \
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

export API_BASE="http://$BIND_HOST:$PORT/v1"
docker logs --tail 100 dsv41-vllm-tp4
curl --fail "${API_BASE%/v1}/health"
curl --fail "$API_BASE/models"
curl --fail "$API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25? Reply with only the number."}],"temperature":0,"max_tokens":256,"stream":false,"chat_template_kwargs":{"thinking":false}}'
```

The service supports text, up to four images per request, structured automatic tool calls, tool-call streaming and reasoning parsing. Use the API request examples below. Stop only the container you created with `docker stop dsv41-vllm-tp4`.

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

## Validation scope

On node2, four MI308X GPUs served this image without patch mounts. For fixed temperature-zero prompts of 513, 24,576, 31,946 and 58,046 input tokens, one warmup preceded 10, 30, 20 and 20 measured requests respectively. Every request succeeded; each group had one response text and one first-token logprob. Prefix caching was disabled for these checks.

In an additional prefix-caching-enabled service check, fixed 31,946- and 58,046-token prompts each completed 30 measured temperature-zero requests after one warmup. All measured requests hit 31,936 and 57,984 cached tokens respectively; each group had one response text and one first-token logprob.

With prefix caching enabled in a separate service check, ShareGPT-derived real-text histories of 154,217 and 609,823 input tokens each completed 30 measured requests after one warmup. The 154K test included 157 messages, a matching tool declaration, `tool_choice=auto` and temperature 1; 29 responses ended normally and one reached its 4,096-token output limit. The 610K test included 615 messages and temperature 0; 20 responses ended normally and 10 reached the same output limit. Neither constructed test showed long fixed-phrase repetition or multi-script output corruption. These were newly constructed requests; the unavailable historical requests from an eight-GPU TP8 system were not replayed, so the historical P1/P2 failures remain unverified.

## Performance results

See [vllm-results.csv](vllm-results.csv). The measurements use the official `vllm bench serve` command inside the image on the same node2 host as the service.

| Test setting | Value |
| --- | --- |
| Measurement date / hardware | 2026-12-22; node2, 4 × MI308X, TP4 |
| Dataset / input | vLLM synthetic `random`, fixed input lengths 1,000, 16,000, 64,000 or 1,000,000 tokens; unique seed and cache salt per point |
| Output | 1,024 generated tokens per request, `--ignore-eos` |
| Concurrency / requests | C1: 10 measured requests; C8: 80 measured requests at every listed input length |
| Warmup / rounds | One separate shape-matched warmup before each measured point; one measured round per point |
| Sampling / cache | Temperature 0, prefix caching disabled; infinite client request rate |
| Metrics | vLLM aggregate output and total token throughput in tokens/s, TTFT/TPOT/ITL/E2E in ms; mean and benchmark-reported p99; unsuccessful or mismatched-length rounds excluded |

All eight measured points completed with zero failures and exact requested input and output lengths. The service's GPU KV cache holds approximately 1.40M tokens in total. For 1M C8, logs showed one request running and seven waiting; the C8 row therefore measures eight concurrent client submissions with server-side queueing. Its reported TTFT and E2E latency include that wait. No 128K-context or C128 scenario is included.

| Input tokens | Output tokens/request | Concurrent clients | Requests | Output tok/s | Total tok/s | Mean TTFT ms | P99 TTFT ms | Mean TPOT ms | P99 TPOT ms | Mean ITL ms | P99 ITL ms | Mean E2E ms | P99 E2E ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,024 | 1 | 10 | 384.46 | 759.91 | 176.60 | 178.84 | 2.43 | 4.73 | 10.17 | 11.03 | 2,663.10 | 5,016.62 |
| 1,000 | 1,024 | 8 | 80 | 531.28 | 1,050.11 | 2,585.00 | 21,760.92 | 12.20 | 40.63 | 41.73 | 181.31 | 15,066.25 | 63,008.53 |
| 16,000 | 1,024 | 1 | 10 | 317.27 | 5,274.59 | 1,186.84 | 1,192.03 | 1.99 | 2.62 | 9.88 | 10.63 | 3,227.24 | 3,866.53 |
| 16,000 | 1,024 | 8 | 80 | 465.74 | 7,742.87 | 2,593.74 | 11,075.16 | 14.45 | 25.47 | 51.67 | 801.55 | 17,372.61 | 27,341.11 |
| 64,000 | 1,024 | 1 | 10 | 146.97 | 9,332.52 | 4,569.43 | 4,579.10 | 2.34 | 3.41 | 10.18 | 10.69 | 6,967.06 | 8,054.98 |
| 64,000 | 1,024 | 8 | 80 | 196.51 | 12,478.64 | 9,286.09 | 31,761.93 | 31.54 | 47.74 | 122.24 | 898.34 | 41,553.80 | 64,235.10 |
| 1,000,000 | 1,024 | 1 | 10 | 8.77 | 8,572.13 | 111,201.40 | 111,287.91 | 5.45 | 6.62 | 11.82 | 12.28 | 116,776.12 | 118,019.63 |
| 1,000,000 | 1,024 | 8 | 80 | 8.97 | 8,768.93 | 867,823.79 | 985,403.70 | 5.58 | 8.72 | 12.10 | 12.33 | 873,532.94 | 990,493.92 |

TTFT is time to first token; TPOT is time per output token; ITL is inter-token latency; E2E is request latency. The table and CSV report the benchmark metrics rounded to two decimal places.

The measured command was run inside the service image on node2. For each point, it was first run with `num_prompts=1` and a different seed and cache salt, then run with the formal request count. In the example below, change `input`, `concurrency`, `num_prompts`, `seed` and `salt` for the other points. The benchmark container had `/data/results` mounted from the host. Keep `BIND_HOST` and `PORT` from the service command.

```bash
input=1000
concurrency=1
num_prompts=10
seed=1100
salt=unique-measured-round-salt
docker exec dsv41-vllm-tp4 python3 -m vllm.entrypoints.cli.main bench serve \
  --backend openai --base-url "http://$BIND_HOST:$PORT" \
  --model DeepSeek-V4.1-Flash-1017 \
  --tokenizer /models/DeepSeek-V4.1-Flash-1017 --tokenizer-mode deepseek_v41 \
  --dataset-name random --random-input-len "$input" --random-output-len 1024 \
  --random-range-ratio 0 --num-prompts "$num_prompts" \
  --max-concurrency "$concurrency" --num-warmups 0 \
  --ready-check-timeout-sec 0 --ignore-eos --request-rate inf \
  --temperature 0 --seed "$seed" --extra-body "{\"cache_salt\":\"$salt\"}" \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --save-detailed --result-dir /data/results
```

## Limitations

The stable TopK change addresses the observed current-host FP4/TP4 prefill tie instability. Historical FP8 MoE nondeterminism used another operator path and was not changed by this image. Model weights are external. Context length includes the complete tokenized prompt and output budget.

[Back to MI308X](../README.md)
