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
  -e HIP_VISIBLE_DEVICES="$GPU_IDS" -e BIND_HOST="$BIND_HOST" -e PORT="$PORT" \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1214:ro" \
  --entrypoint python3 "$image" /opt/dsv41/entry.py
```

<details>
<summary>Effective vLLM command for the default profile</summary>

The default image wrapper unsets `HIP_VISIBLE_DEVICES`. The launch command above
runs the bundled Python entrypoint directly to preserve the selected GPUs.
It starts the following vLLM command inside the container.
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

### ShareGPT with vLLM Bench

We ran the official `vllm bench serve` client against the existing 1214 service
on 2026-12-16. It used the same vLLM build, weights, TP4 settings and DSpark
profile as above, with a host-mounted FlyDSL cache. The refreshed image bundles
those cache files. We verified that it produces identical benchmark inputs.

| Test setting | Value |
| --- | --- |
| Source | [ShareGPT V3 cleaned split](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca), 64 distinct prompts per length |
| Client | `vllm bench serve`, `openai-chat`, streaming, `/v1/chat/completions`, local host |
| Dataset mode | `custom` JSONL, fixed order, no oversampling or synthetic padding |
| Request length | Exactly 1,024 or 8,192 input tokens including the chat template, then 1,024 output tokens |
| Sampling | Thinking off, temperature 0, `--ignore-eos`, prefix caching disabled |
| Client concurrency | 1, 8, 16 and 32 with 8, 16, 32 and 64 measured requests per round, respectively |
| Repetitions | Three independent runs per point, each with one excluded warmup request |

We kept each selected user turn intact and trimmed earlier context from the
left. For 8K, we first reassembled overlapping fragments from the same
conversation by turn offset. We sent the transcript as a single user message.
The first N prompts from each file were reused in each round. The two lengths
use different samples. The fixed output budget measures serving performance
only and does not grade the answers.

| Input tokens | Output tokens | Concurrency | Successful requests | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,024 | 1 | 24/24 | 248.390 | 496.779 | 179.652 | 3.864 |
| 1,024 | 1,024 | 8 | 48/48 | 551.633 | 1,103.267 | 505.459 | 12.478 |
| 1,024 | 1,024 | 16 | 96/96 | 711.860 | 1,423.720 | 814.378 | 20.929 |
| 1,024 | 1,024 | 32 | 192/192 | 714.007 | 1,428.014 | 17,466.046 | 21.285 |
| 8,192 | 1,024 | 1 | 24/24 | 241.458 | 2,173.124 | 630.079 | 3.525 |
| 8,192 | 1,024 | 8 | 48/48 | 449.686 | 4,047.171 | 1,870.597 | 14.519 |
| 8,192 | 1,024 | 16 | 96/96 | 551.712 | 4,965.404 | 3,120.154 | 25.152 |
| 8,192 | 1,024 | 32 | 192/192 | 558.052 | 5,022.469 | 24,680.976 | 26.415 |

[Download the results and latency percentiles (CSV)](vllm-results.csv).
All 720 measured ShareGPT requests completed with the specified token counts.
The table and CSV average three runs, including each run's P99 where available.
Total throughput counts both input and generated tokens. TTFT includes queueing.
TPOT measures time per output token after the first. With speculative decoding,
a stream event can contain several tokens, so vLLM's reported ITL can differ
from TPOT. Small sample sizes limit interpretation of P99.

C32 means up to 32 outstanding client requests. The server kept
`--max-num-seqs 16` throughout. One-second samples of the vLLM metrics showed up to 16 running requests and up to 29 waiting at C32. These peaks occurred at different times.

<details>
<summary>Prepare the ShareGPT inputs and reproduce all eight measurements</summary>

Use a new working directory on the Docker host. Keep the service running and
retain the launch variables above. The preparation step reads only the dataset
and tokenizer. Keep detailed responses local.

```bash
set -eu
dataset=ShareGPT_V3_unfiltered_cleaned_split.json
url=https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
revision=192ab2185289094fc556ec8ce5ce1e8e587154ca
curl -fL "$url/resolve/$revision/$dataset" -o "$dataset"
echo "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4  $dataset" | sha256sum -c -
cat > prepare_sharegpt.py <<'PYTHON'
import hashlib, json, sys
from pathlib import Path
from tokenizers import Tokenizer

source = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(source).hexdigest() == '35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4'
rows = json.loads(source)
tok = Tokenizer.from_file(sys.argv[2])

def encode(s):
    return tok.encode(s, add_special_tokens=False).ids

def conversations(size):
    groups = {}
    for row in rows:
        key, offset = row['id'].rsplit('_', 1)
        if size == 1024:
            yield key, row['conversations']
        else:
            groups.setdefault(key, {})[int(offset)] = row['conversations']
    for key, parts in groups.items():
        turns = []
        for start, part in sorted(parts.items()):
            overlap = len(turns) - start
            if overlap < 0 or turns[start:] != part[:overlap]:
                break
            turns.extend(part[overlap:])
        yield key, turns

def prompt(turns, size):
    history = []
    for turn in turns:
        user = turn['from'] == 'human'
        text = turn['value'].strip()
        if user and 30 <= len(text) < size*3 and sum(map(len, history)) > size*1.35:
            tail = '\n\nUser: ' + text
            if len(encode(tail)) > size-50:
                return
            ids = encode('\n\n'.join(history) + tail)
            if len(ids) >= size-4:
                s = tok.decode(ids[-(size-4):], skip_special_tokens=False)
                if not s.startswith('�') and s.endswith(tail) and len(encode(s)) == size-4:
                    return s
                return
        history.append(('User: ' if user else 'Assistant: ') + text)

for size in (1024, 8192):
    used, texts = set(), set()
    with open(f'{size}.jsonl', 'w', encoding='utf-8') as out:
        for key, turns in conversations(size):
            if key in used:
                continue
            s = prompt(turns, size)
            if s and s not in texts:
                print(json.dumps(dict(prompt=s, output_tokens=1024), ensure_ascii=False), file=out)
                used.add(key)
                texts.add(s)
                if len(texts) == 64:
                    break
    assert len(texts) == 64
PYTHON
dataset=ShareGPT_V3_unfiltered_cleaned_split.json
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261214
mkdir -p sharegpt-inputs
docker run --rm -i --network none --cpus 2 --user "$(id -u):$(id -g)" \
  -v "$PWD/$dataset:/data/sharegpt.json:ro" \
  -v "$model_dir/tokenizer.json:/data/tokenizer.json:ro" \
  -v "$PWD/sharegpt-inputs:/out" -w /out --entrypoint python3 "$image" \
  - /data/sharegpt.json /data/tokenizer.json < prepare_sharegpt.py
sha256sum sharegpt-inputs/*.jsonl
```

Run the benchmark from the same shell. Each point uses the official client
in the serving container. The client saves one detailed result per run.

```bash
#!/usr/bin/env bash
set -euo pipefail
umask 077
container=dsv41-vllm-tp4-1214
model=DeepSeek-V4.1-Flash-1214
work=$(docker exec "$container" mktemp -d)
out=$(mktemp -d ./sharegpt-results.XXXXXX)
echo "Saving measured results in $out"
for length in 1024 8192; do
  docker cp "sharegpt-inputs/$length.jsonl" "$container:$work/$length.jsonl"
  for c in 1 8 16 32; do
    n=$((2*c))
    if [ "$c" = 1 ]; then n=8; fi
    for r in 1 2 3; do
      f="$length-c$c-r$r.json"
      docker exec -e HF_HUB_OFFLINE=1 -e HIP_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}" \
        "$container" vllm bench serve --backend openai-chat \
        --base-url "http://${BIND_HOST:-127.0.0.1}:${PORT:-18086}" \
        --endpoint /v1/chat/completions --model "$model" \
        --tokenizer "/models/$model" --tokenizer-mode deepseek_v41 \
        --dataset-name custom --dataset-path "$work/$length.jsonl" \
        --custom-output-len 1024 --disable-shuffle --no-oversample \
        --skip-chat-template --num-prompts "$n" --max-concurrency "$c" \
        --num-warmups 1 --ignore-eos --temperature 0 \
        --extra-body '{"chat_template_kwargs":{"thinking":false}}' \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
        --save-result --save-detailed --result-dir "$work" --result-filename "$f"
      docker cp "$container:$work/$f" "$out/"
      python3 - "$out/$f" "$n" "$length" <<'PY'
import json, sys
x = json.load(open(sys.argv[1]))
n, length = map(int, sys.argv[2:])
assert x['completed'] == n and x['failed'] == 0
assert x['input_lens'] == [length]*n and x['output_lens'] == [1024]*n
assert all(t.strip() for t in x['generated_texts']) and not any(x['errors'])
PY
      docker exec "$container" rm -- "$work/$f"
    done
  done
  docker exec "$container" rm -- "$work/$length.jsonl"
done
docker exec "$container" rmdir "$work"
```

</details>

### Earlier PG19 long-context measurement

The Dec 15 run used a separate closed-loop streaming client with PG19 text,
temperature 0.7, thinking disabled, prefix caching off and one excluded warmup.
Three single requests used 1,047,552 input tokens and 1,024 output tokens each.
The last CSV row records this earlier test separately from the ShareGPT matrix.

| Input tokens | Output tokens | Concurrency | Successful requests | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,047,552 | 1,024 | 1 | 3/3 | 7.221 | 7,394.757 | 118,505.767 | 30.815 |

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
