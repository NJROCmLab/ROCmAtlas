# DeepSeek-V4.1-Flash-1017 — vLLM on MI308X

**Configuration:** FP4 experts / FP8 weights · FP8 MLA and indexer KV caches · TP4 or TP8 · DSpark 5/3/1

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 or 8 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Host OS / kernel | Ubuntu 24.04.4 LTS / `6.8.0-149-generic` |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017), original FP4 expert / FP8 checkpoint; weights are mounted separately |
| Image | `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261224` |
| Registry manifest digest | `sha256:cb9fe09cd4e3e0ddcff6134d2533c3bc9a11078235567babce282f84e7935864` |
| Published image config ID | `sha256:ba733b2fb7e88f4ec41fa72220fcbd528e7219da1a95e62a12f10ab6b09126cd` |
| Runtime | vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0`, Python 3.12.16 |
| Model revision | Full immutable weight hash was not available for this local checkpoint; mount the exact DeepSeek-V4.1-Flash-1017 release |
| Parallelism | TP4 on four MI308X GPUs or TP8 on eight MI308X GPUs; the image selects the corresponding optimized profile at launch |
| Context / scheduling | Maximum 1,048,576 tokens including output; maximum 12,288 batch tokens and 16 sequences |
| Cache | FP8 MLA and indexer KV caches; prefix caching disabled in the deployment command |
| Speculative decoding | DSpark: five draft tokens at batch 1–4, three at 5–8 and one at 9–16 |

The image includes the sparse indexer prefill TopK tie fix and the DeepSeek V4.1 parser fix. Separate TP4 and TP8 profiles package the optimized sparse attention, AITER MXFP4 MoE and mono decode paths. It needs no runtime patch mount or source installation.

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261224
```

## Start the complete service

Set the model and cache paths for your host. Set `TP=4` or `TP=8` and choose that many idle MI308X devices with `GPU_IDS`. The default host binding is loopback; set `BIND_HOST` to a private interface address if remote clients need access.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
cache_dir=/path/to/cache/dsv41
results_dir=/path/to/results/dsv41
mkdir -p "$cache_dir" "$results_dir"
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261224
TP=${TP:-4}
case "$TP" in
  4) GPU_IDS=${GPU_IDS:-0,1,2,3} ;;
  8) GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7} ;;
  *) echo 'TP must be 4 or 8' >&2; exit 1 ;;
esac
BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18086}

docker run -d --name "dsv41-vllm-tp$TP" --init --restart unless-stopped \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -v "$cache_dir:/mono-cache" \
  -v "$results_dir:/data/results" \
  -e HIP_VISIBLE_DEVICES="$GPU_IDS" \
  -e VLLM_ROCM_USE_AITER_FP4BMM=0 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" \
  --entrypoint /opt/dsv41/tp4/serve "$image" \
  /models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name DeepSeek-V4.1-Flash-1017 --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --host "$BIND_HOST" --port "$PORT" --tensor-parallel-size "$TP" \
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
docker logs --tail 100 "dsv41-vllm-tp$TP"
curl --fail "${API_BASE%/v1}/health"
curl --fail "$API_BASE/models"
curl --fail "$API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25? Reply with only the number."}],"temperature":0,"max_tokens":256,"stream":false,"chat_template_kwargs":{"thinking":false}}'
```

The wrapper selects the optimized TP4 or TP8 profile from `--tensor-parallel-size`. The service supports text, up to four images per request, structured automatic tool calls, tool-call streaming and reasoning parsing. Use the API request examples below. Stop only the container you created with `docker stop "dsv41-vllm-tp$TP"`.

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

The packaged image started on both four and eight MI308X GPUs without patch
mounts. The selected TP4 and TP8 profiles were active in the running Python
installation; server logs confirmed AITER FP4 MoE, DSpark and mono decode.
With prefix caching disabled, fixed temperature-zero prompts of 513, 24,576
and 58,046 input tokens were each warmed up once and then replayed 10, 20 and
20 times per GPU layout. Every request succeeded. Each group had one response
text and one first-token logprob, with zero cached prompt tokens.

On TP8, a constructed ShareGPT-derived Agent history of 609,823 input tokens
returned nonempty content in 10/10 temperature-zero requests with
`thinking:false`. A separate 154,217-token, 157-message tool history with
`tool_choice=auto` and temperature 1 stopped normally in 10/10 requests.
Neither group showed a long fixed-phrase loop or multi-script corruption;
prefix caching was disabled. The corresponding historical request bodies are
unavailable, so these newly constructed tests do not establish that their
original failures are fixed.

The same 609,823-token request with a 256-token output budget and fixed seed
returned six different complete texts in six temperature-zero repeats. The
first-token logprob matched, but a later generation logprob differed as early
as token two.
The deployed profile does not guarantee identical long-context text across
repeats. The original P3/P5 customer prompts are unavailable for direct
replay, and the historical FP8 MoE operator is outside this FP4 image path.

For the same long Agent history with `thinking:true`, all 10 requests exhausted
a 4,096-token reasoning budget without final content. Three additional
requests with a 16,384-token output budget returned content; two stopped
normally and one reached the budget. For long, complex Agent requests that
require a final answer within a small budget, send `thinking:false` explicitly.

## Performance results

The 16 measurements below use the official `vllm bench serve` command on the
selected runtime, packaged in the published image. See
[vllm-results.csv](vllm-results.csv) for the corresponding
mean and p99 metrics. Each TP configuration is one service instance on four
or eight MI308X GPUs, respectively. The model is the original FP4 expert /
FP8 weight checkpoint.

| Test setting | Value |
| --- | --- |
| Measurement date | 2026-12-24 to 2026-12-25 |
| Dataset / input | vLLM synthetic `random`; exactly 1,000, 16,000, 64,000 or 1,000,000 input tokens |
| Output | Exactly 1,024 generated tokens per request; `--ignore-eos` |
| Concurrency / requests | C1: 10 measured requests; C8: 80 measured requests at each input length |
| Warmup / rounds | One separate shape-matched warmup request before each measured point; one measured round per point |
| Sampling / cache | Temperature 0; prefix caching disabled; unique cache salt per point; infinite client request rate |
| Units | Mean TTFT, TPOT and ITL in milliseconds; aggregate output and total token throughput in tokens/s |

All 16 measured points completed with zero failures and exact requested input
and output lengths. TTFT includes any server-side scheduling wait. These are
aggregate `vllm bench serve` metrics, so output throughput is not a standalone
decode-only rate. No 128K-input or C128 scenario was run.

### TP4

| Input type | Input tokens | Output tokens/request | Concurrency | Requests | Mean TTFT ms | Mean TPOT ms | Mean ITL ms | Output tok/s | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 1,000 | 1,024 | 1 | 10 | 148.62 | 2.39 | 9.77 | 395.41 | 781.56 |
| Short | 1,000 | 1,024 | 8 | 80 | 860.37 | 9.21 | 30.87 | 777.60 | 1,536.97 |
| Medium | 16,000 | 1,024 | 1 | 10 | 1,102.11 | 1.85 | 11.06 | 341.96 | 5,685.15 |
| Medium | 16,000 | 1,024 | 8 | 80 | 2,304.75 | 12.47 | 46.30 | 540.15 | 8,979.93 |
| Long | 64,000 | 1,024 | 1 | 10 | 4,323.18 | 1.96 | 9.64 | 161.83 | 10,275.97 |
| Long | 64,000 | 1,024 | 8 | 80 | 11,128.81 | 28.12 | 113.66 | 203.60 | 12,928.67 |
| Ultra-long | 1,000,000 | 1,024 | 1 | 10 | 108,042.89 | 5.11 | 11.26 | 9.04 | 8,837.67 |
| Ultra-long | 1,000,000 | 1,024 | 8 | 80 | 261,448.51 | 577.76 | 1,175.73 | 9.57 | 9,357.25 |

### TP8

| Input type | Input tokens | Output tokens/request | Concurrency | Requests | Mean TTFT ms | Mean TPOT ms | Mean ITL ms | Output tok/s | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 1,000 | 1,024 | 1 | 10 | 145.01 | 2.12 | 8.25 | 443.24 | 876.08 |
| Short | 1,000 | 1,024 | 8 | 80 | 226.62 | 6.03 | 20.40 | 1,258.88 | 2,488.25 |
| Medium | 16,000 | 1,024 | 1 | 10 | 887.78 | 1.66 | 8.17 | 395.67 | 6,577.99 |
| Medium | 16,000 | 1,024 | 8 | 80 | 1,803.33 | 9.48 | 35.07 | 704.57 | 11,713.46 |
| Long | 64,000 | 1,024 | 1 | 10 | 3,518.10 | 1.72 | 8.34 | 194.02 | 12,320.43 |
| Long | 64,000 | 1,024 | 8 | 80 | 10,315.29 | 21.02 | 87.03 | 254.32 | 16,149.09 |
| Ultra-long | 1,000,000 | 1,024 | 1 | 10 | 96,040.07 | 4.48 | 9.64 | 10.18 | 9,947.87 |
| Ultra-long | 1,000,000 | 1,024 | 8 | 80 | 237,932.39 | 500.81 | 1,009.51 | 10.80 | 10,553.77 |

TTFT is time to first token; TPOT is time per output token; ITL is inter-token
latency. The table follows the reference PDF's mean-metric order and adds the
requested output length and measured request count. The CSV retains p99 TTFT,
TPOT, ITL and end-to-end latency. vLLM's ITL can reflect intervals between
streamed chunks rather than individual output tokens.

The following example is the measured 1K/C1 shape. Run it once with
`num_prompts=1` and a different seed and salt for the separate warmup, then
run the measured command with `num_prompts=10`. Adjust the input length,
concurrency and measured count for other rows. The benchmark container needs
`/data/results` mounted as in the service command.

```bash
input=1000
concurrency=1
num_prompts=10
seed=1108
salt=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
docker exec "dsv41-vllm-tp$TP" python3 -m vllm.entrypoints.cli.main bench serve \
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

The stable TopK change addresses the observed FP4/TP4 prefill tie instability.
Historical FP8 MoE nondeterminism used another operator path and was not
changed by this image. The deployed FP4 profiles completed their 1,024-token
output benchmarks without the minute-per-token stall seen in a separate native
FP4/default-graph experiment; that old configuration was not repaired here.
Model weights are external. Context length includes the complete tokenized
prompt and output budget.

[Back to MI308X](../README.md)
