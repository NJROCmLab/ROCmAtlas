# DeepSeek-V4.1-Flash-1017 — vLLM on MI308X

**Configuration:** FP4 experts / FP8 weights · FP8 MLA and indexer KV caches · TP4 or TP8 · DSpark 5/3/1

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 or 8 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Host OS / kernel | Ubuntu 24.04.4 LTS / `6.8.0-149-generic` |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017), original FP4 expert / FP8 checkpoint; weights are mounted separately |
| Image | `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261226-2` |
| Registry manifest digest | `sha256:da03ba1c67580ab26aad5927336abe2479b440d217cab2aeab6da2303f6ec2ff` |
| Published image config ID | `sha256:2b7719a0f74093aea3e2ee7c794b55d5b4b176d24d4b4a9f99a6cad7683793fd` |
| Runtime | vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0`, Python 3.12.16 |
| Model revision | Full immutable weight hash was not available for this local checkpoint; mount the exact DeepSeek-V4.1-Flash-1017 release |
| Parallelism | TP4 on four MI308X GPUs or TP8 on eight MI308X GPUs; the image selects the corresponding optimized profile at launch |
| Context / scheduling | Maximum 1,048,576 tokens including output; maximum 16,384 batch tokens and 16 sequences |
| Cache | FP8 MLA and indexer KV caches; prefix caching disabled in the deployment command |
| Speculative decoding | DSpark: five draft tokens at batch 1–4, three at 5–8 and one at 9–16 |

The image packages the optimized sparse attention, AITER MXFP4 MoE and mono decode paths for TP4 and TP8. It also includes literal control-token sanitization and a fix for empty historical thinking blocks. The serving runtime requires no patch mount or source installation.

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261226-2
```

## Start the complete service

Set the model and cache paths for your host. Set `TP=4` or `TP=8` and choose that many idle MI308X devices with `GPU_IDS`. The default host binding is loopback; set `BIND_HOST` to a private interface address if remote clients need access.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
cache_dir=/path/to/cache/dsv41
results_dir=/path/to/results/dsv41
mkdir -p "$cache_dir" "$results_dir"
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261226-2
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
  --max-model-len 1048576 --max-num-batched-tokens 16384 --max-num-seqs 16 \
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
For long Agent histories, set a sufficient total `max_tokens` and bound the
reasoning portion with `thinking_token_budget`. On the tested near-1M tool
history on TP8, a budget of 1,536 repeated a tool call; a budget of 4,096
with `max_tokens: 16384` allowed a final answer after the tool result in one
replay. The same 4,096-budget request on TP4 repeated that tool call, so
raising the budget is not a general loop fix. For a
request that does not require reasoning, `"chat_template_kwargs":{"thinking":false}`
with `max_tokens: 8192` produced a complete answer without another tool call
in the same constructed long-history task on TP8. The matching published TP4
image also returned a final answer with `finish_reason: stop`, 3,539 output
tokens and no repeated tool call. Setting `tool_choice: "none"` alone on the
thinking-mode TP4 follow-up returned raw tool-call markup in the answer;
do not treat that setting as a loop fix. Three further TP4 replays of the
thinking-disabled request also returned task-related final answers with
`finish_reason: stop`, no tool calls and no raw tool markup. Their exact
wording differed, so this is a loop mitigation rather than a determinism fix.
For a
bounded response to a repeated-token loop, the request
can also set `"repetition_detection":{"min_pattern_size":3,"max_pattern_size":32,"min_count":5}`.
The server then returns `finish_reason: "repetition"` when that pattern is
detected. Treat that response as incomplete and retry with a shorter history
or a different prompt; the detector does not generate a final answer and
does not catch the same tool call repeated across separate requests. In the
application, cap the number of Agent turns. For read-only tools such as a
reference loader, compare the tool name and canonical JSON arguments against
previously fulfilled calls; on a duplicate, stop that call, compact the
history and ask for a final answer. Do not silently execute it again.
The application can check a proposed call against completed read-only calls
in the conversation before executing it. Compare canonical JSON arguments
after matching each assistant `tool_call.id` to its returned `tool_call_id`;
stop and compact the history if a completed call repeats. Only allowlist
stable read-only functions. A repeated state-changing call can be intentional
and must not be suppressed by this rule.
Declare the tools the agent can actually call and use
`"tool_choice": "auto"` when tool calls are allowed. Prefix caching remains
disabled in the deployment command because long cached replays can change
generation. These settings do not guarantee an answer will fit every output
budget.
Literal spellings of DeepSeek control markers in user and tool text are
encoded as ordinary text by default, so quoted examples such as `</think>`
do not change the prompt structure.

## Validation scope

The TP8 service started without patch mounts; its logs confirmed AITER FP4
MoE, DSpark and mono decode. With prefix caching disabled, a reconstructed
491,643-token Agent history based on a saved Terminal Bench trace completed
one warmup and eight simultaneous temperature-zero requests. All eight
returned structured tool calls, with no sustained short-phrase loop. The
trace's original model was different, and the system/task/tools were
reconstructed; the original customer P1 request body is unavailable.

A separate 154,217-token ShareGPT-derived Invoice/DDD history, with thinking
disabled and temperature 1, completed 30 requests with distinct seeds. All
30 returned task-related content: 28 stopped normally and two reached the
4,096-token limit. No response showed the reported multi-script corruption
or long repeated phrases. The original P2 request body is also unavailable.

For a constructed near-1M Agent history, declaring the available tools and
using `tool_choice: "auto"` turned a raw `load_reference` string into a
structured tool call. After a tool result, the input was 1,000,243 tokens;
`thinking_token_budget: 1536`
still requested the same tool again on TP8. Raising that budget to 4,096 and
allowing 16,384 total output tokens produced a 10,933-token TP8 final answer
without a repeated call or detector stop; the TP4 replay at 4,096 still
repeated the call. A single request without tools
returned raw tool-call markup instead of an answer. Applications should
validate `finish_reason` and bound repeated tool calls across turns.
Disabling thinking on the matching near-1M tool follow-up also returned a
5,261-token TP8 final answer and a 3,539-token TP4 final answer, both with
`finish_reason: stop` and no tool call.
Appending a concise "reference already loaded" reminder to the latest tool
result prevented a repeat call in one TP8 thinking-mode test, but that response
still reached its 8,192-token output limit. The matching TP4 reminder test
with a 16,384-token limit still repeated the call. Check the finish reason
before accepting a response as complete.

The eight concurrent temperature-zero Agent requests followed three text
paths and eight log-probability paths. Identical output under concurrent
long-context inference is not guaranteed. The historical FP8 MoE operator
is outside this FP4 image path.

## Performance results

The 16 measurements below use the official `vllm bench serve` command on the
selected runtime, packaged in the published image. See
[vllm-results.csv](vllm-results.csv) for the corresponding
mean and p99 metrics. Each TP configuration is one service instance on four
or eight MI308X GPUs, respectively. The model is the original FP4 expert /
FP8 weight checkpoint.

| Test setting | Value |
| --- | --- |
| Measurement date | 2026-12-26 |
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
| Short | 1,000 | 1,024 | 1 | 10 | 152.07 | 2.39 | 9.78 | 394.42 | 779.59 |
| Short | 1,000 | 1,024 | 8 | 80 | 872.07 | 9.10 | 31.15 | 792.24 | 1,565.92 |
| Medium | 16,000 | 1,024 | 1 | 10 | 1,049.57 | 1.92 | 9.74 | 339.74 | 5,648.24 |
| Medium | 16,000 | 1,024 | 8 | 80 | 2,161.75 | 12.07 | 45.54 | 559.93 | 9,308.86 |
| Long | 64,000 | 1,024 | 1 | 10 | 4,191.46 | 1.97 | 9.63 | 164.89 | 10,470.38 |
| Long | 64,000 | 1,024 | 8 | 80 | 12,404.59 | 26.54 | 110.94 | 205.62 | 13,056.82 |
| Ultra-long | 1,000,000 | 1,024 | 1 | 10 | 107,344.22 | 5.16 | 11.29 | 9.09 | 8,888.59 |
| Ultra-long | 1,000,000 | 1,024 | 8 | 80 | 298,141.62 | 530.70 | 1,084.10 | 9.66 | 9,444.40 |

### TP8

| Input type | Input tokens | Output tokens/request | Concurrency | Requests | Mean TTFT ms | Mean TPOT ms | Mean ITL ms | Output tok/s | Total tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 1,000 | 1,024 | 1 | 10 | 147.11 | 2.12 | 8.26 | 442.15 | 873.93 |
| Short | 1,000 | 1,024 | 8 | 80 | 213.15 | 6.06 | 20.48 | 1,260.52 | 2,491.50 |
| Medium | 16,000 | 1,024 | 1 | 10 | 838.79 | 1.61 | 8.23 | 411.13 | 6,834.99 |
| Medium | 16,000 | 1,024 | 8 | 80 | 1,897.24 | 9.48 | 34.33 | 697.90 | 11,602.53 |
| Long | 64,000 | 1,024 | 1 | 10 | 3,411.46 | 1.73 | 8.29 | 197.78 | 12,558.85 |
| Long | 64,000 | 1,024 | 8 | 80 | 10,686.20 | 20.46 | 83.99 | 254.72 | 16,174.54 |
| Ultra-long | 1,000,000 | 1,024 | 1 | 10 | 94,907.77 | 4.05 | 9.64 | 10.34 | 10,105.70 |
| Ultra-long | 1,000,000 | 1,024 | 8 | 80 | 301,554.49 | 424.26 | 858.11 | 11.07 | 10,822.04 |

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

Temperature-zero long-context output remains numerically variable under
concurrency. The original P1/P2 request bodies were unavailable, so the
constructed replay results do not prove those failures cannot recur. The
historical FP8 MoE nondeterminism used another operator path and was not
changed by this image. The deployed FP4 profiles completed their 1,024-token
output benchmarks without the minute-per-token stall seen in a separate native
FP4/default-graph experiment; that old configuration was not repaired here.
Model weights are external. Context length includes the complete tokenized
prompt and output budget.

[Back to MI308X](../README.md)
