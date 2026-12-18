# DeepSeek-V4.1-Flash-1214 — vLLM on MI308X

**Configuration** FP4 expert / FP8 weights · FP8 KV/index cache · TP4 · DSpark 3/3/1/1

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Host | Ubuntu 24.04.4, Linux 6.8.0-149-generic, amdgpu 7.2.3.31700100 |
| Container | Ubuntu 22.04.5 |
| Model | [DeepSeek-V4.1-Flash-1214](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214), original FP4 expert / FP8 checkpoint |
| Image | `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218` |
| Runtime | vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0`, Python 3.12.16, Triton `3.8.0+git669b31ac`, FlyDSL 0.4.2 |
| Parallelism | TP4 |
| Cache | FP8 MLA KV and FP8 indexer KV; prefix caching disabled |
| Speculative decoding | DSpark, 3 draft tokens for batches of 1–8 requests and 1 for 9–64 |
| Context / scheduling | 1,048,576 tokens including output; batch-token limit 12,288; maximum sequences 64 |
| Multimodal | Up to four images per request; automatic and streaming tool calls; reasoning parser |
| Registry digest | `sha256:4c158840730ce000ce1bbc6df75ad5ef1ce06a3772196f28edcae3782035af55` |
| Config digest | `sha256:d8f0740888d06c2cdb50a2b838a55916b2f16c19dc6768711eeb7b71ad4e8caa` |

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218
```

The December 18 tag was refreshed in place. Pull it again and recreate the
container to use the updated attention projection. Check the registry digest
above before starting the service. This image includes the optimized TP4 launcher and 348 compiled
FlyDSL artifacts for gfx942. Keep `/mono-cache` unmounted so the service can
use these files. Additional kernels may compile during warmup.

To verify the bundled files without using GPUs, run

```bash
docker run --rm --network none --entrypoint sh docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218 -c 'sha256sum --quiet -c /opt/dsv41/SHA256SUMS && cd /opt/dsv41/tp4 && sha256sum --quiet -c SHA256SUMS'
```

## Start the complete service

Download the [1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
separately. Set `model_dir` to the directory containing `config.json` and the weights.
Select four idle GPUs. The command uses loopback by default. Use the supplied
`/opt/dsv41/tp4/serve` entrypoint. It verifies the optimized files, copies them
into the container's writable Python installation and starts vLLM with
`uclampset -m 1024`. No host code mounts are required. At batch size 64,
one draft and one verification position per request fill a single 128-row
fused kernel. Do not increase the draft count at this batch size.

The measurements below used GPUs 4–7 with CPUs 96–191 and 288–383 on NUMA
node 1. Check `rocm-smi --showtoponuma` and `lscpu -e=CPU,NODE` on your host
before applying the optional CPU binding.
The 1,048,576-token limit includes both input and output.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1214
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218
GPU_IDS=${GPU_IDS:-0,1,2,3}
BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18086}
CPU_BIND=()
# On the benchmark host only, use the following two settings together.
# GPU_IDS=4,5,6,7
# CPU_BIND=(--cpuset-cpus 96-191,288-383 --cpuset-mems 1)

docker run -d --name dsv41-vllm-tp4-1214 --init "${CPU_BIND[@]}" \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES="$GPU_IDS" \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1214:ro" \
  --entrypoint /opt/dsv41/tp4/serve "$image" \
  /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --host "$BIND_HOST" --port "$PORT" --tensor-parallel-size 4 \
  --limit-mm-per-prompt '{"image":4}' \
  --block-size 64 --kv-cache-dtype fp8_ds_mla \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 1048576 --max-num-batched-tokens 12288 --max-num-seqs 64 \
  --no-enable-prefix-caching --enable-prompt-tokens-details \
  --no-enable-extensible-kv-cache --gpu-memory-utilization 0.9 \
  --moe-backend aiter_triton_mxfp4_bf16 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,48,64]}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":false,"num_speculative_tokens_per_batch_size":[[1,4,3],[5,8,3],[9,16,1],[17,64,1]]}' \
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

## Eight GPUs with two TP4 instances

Clients send OpenAI-compatible requests to a single HAProxy gateway at
`http://127.0.0.1:18086/v1`. The gateway forwards requests to two independent
TP4 services on the same host.

```text
                              +-- replica_a  127.0.0.1:18089  GPUs 0-3
client --> HAProxy :18086 ----+
                              +-- replica_b  127.0.0.1:18087  GPUs 4-7
```

Use this standalone example on an eight-GPU host with both groups free.
Choose either this layout or the single-instance command above. Both servers
load the same read-only checkpoint. Each has its own scheduler, GPU memory,
KV cache and 1,048,576-token context limit per request. Allow host memory for
both CPU offloads. Keep the embedded kernel caches inside the two containers.

| Instance | GPUs | Local OpenAI API | Parallelism |
| --- | --- | --- | --- |
| A | 0,1,2,3 | `http://127.0.0.1:18089/v1` | TP4 |
| B | 4,5,6,7 | `http://127.0.0.1:18087/v1` | TP4 |

### Start the two backends

Set the checkpoint path and run both instances from Bash. The default
commands leave CPU placement to the host. For explicit NUMA placement,
check the topology first and pass the matching Docker CPU flags to each
function call. The comments show the bindings for the benchmark host.

```bash
set -euo pipefail
model_dir=/path/to/DeepSeek-V4.1-Flash-1214
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218
test -f "$model_dir/config.json"
docker pull "$image"

start_dsv41_tp4() {
  local name=$1 gpus=$2 port=$3
  shift 3
  docker run -d --name "$name" --init "$@" \
    --network host --ipc host --device /dev/kfd --device /dev/dri \
    --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
    -e HIP_VISIBLE_DEVICES="$gpus" \
    -v "$model_dir:/models/DeepSeek-V4.1-Flash-1214:ro" \
    --entrypoint /opt/dsv41/tp4/serve "$image" \
    /models/DeepSeek-V4.1-Flash-1214 \
    --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 \
    --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --host "127.0.0.1" --port "$port" --tensor-parallel-size 4 \
    --limit-mm-per-prompt '{"image":4}' \
    --block-size 64 --kv-cache-dtype fp8_ds_mla \
    --attention-config '{"indexer_kv_dtype":"fp8"}' \
    --engram-config '{"cpu_offload":true}' \
    --max-model-len 1048576 --max-num-batched-tokens 12288 --max-num-seqs 64 \
    --no-enable-prefix-caching --enable-prompt-tokens-details \
    --no-enable-extensible-kv-cache --gpu-memory-utilization 0.9 \
    --moe-backend aiter_triton_mxfp4_bf16 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,48,64]}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":false,"num_speculative_tokens_per_batch_size":[[1,4,3],[5,8,3],[9,16,1],[17,64,1]]}' \
    --monokernel
}

start_dsv41_tp4 dsv41-1214-a 0,1,2,3 18089
start_dsv41_tp4 dsv41-1214-b 4,5,6,7 18087
# Optional arguments for A on the benchmark host
#   --cpuset-cpus 0-95,192-287 --cpuset-mems 0
# Optional arguments for B on the benchmark host
#   --cpuset-cpus 96-191,288-383 --cpuset-mems 1
```

Check both logs during startup. The direct ports below are for diagnostics. After both servers are ready, verify each
model ID and send a chat request to each endpoint.

```bash
docker logs --tail 20 dsv41-1214-a
docker logs --tail 20 dsv41-1214-b
for port in 18089 18087; do
  base="http://127.0.0.1:$port"
  echo "Checking $base"
  curl -fsS "$base/health"
  curl -fsS "$base/v1/models"
  curl -fsS "$base/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"What is 17 plus 25? Reply with only the number."}],"temperature":0,"max_tokens":256,"stream":false,"chat_template_kwargs":{"thinking":false}}'
  echo
done
```

### Start the HAProxy gateway

Run this on the same Linux host. Keep port 18086 free. HAProxy uses
`leastconn` to select a healthy backend and caps each at 64 active connections.
It checks `/health` every three seconds. Two failed checks take a backend
out of rotation and two successful checks bring it back. New requests can
continue on the healthy replica. An interrupted generation cannot migrate
between servers. Retries are disabled to avoid replaying a partially delivered
stream. The two-hour client and server timeouts apply to inactivity.

```bash
set -euo pipefail
gateway_dir=$(mktemp -d)
cat > "$gateway_dir/haproxy.cfg" <<'HAPROXY'
global
    maxconn 2048
    nbthread 2

defaults
    mode http
    timeout connect 5s
    timeout http-request 60s
    timeout http-keep-alive 30s
    timeout queue 15m
    timeout client 2h
    timeout server 2h
    timeout check 5s
    retries 0

frontend dsv41
    bind 127.0.0.1:18086
    default_backend tp4

backend tp4
    balance leastconn
    option http-server-close
    option httpchk GET /health
    http-check expect status 200
    http-response set-header X-DSV41-Backend %[srv_name]
    default-server inter 3s fall 2 rise 2 maxconn 64
    server replica_a 127.0.0.1:18089 check
    server replica_b 127.0.0.1:18087 check
HAPROXY
chmod 644 "$gateway_dir/haproxy.cfg"
gateway_image=haproxy:2.8-alpine
cfg=/usr/local/etc/haproxy/haproxy.cfg
docker run --rm --network host \
  -v "$gateway_dir/haproxy.cfg:$cfg:ro" "$gateway_image" haproxy -c -f "$cfg"
docker run -d --name dsv41-1214-gateway --network host \
  -v "$gateway_dir/haproxy.cfg:$cfg:ro" "$gateway_image" haproxy -W -db -f "$cfg"
```

Keep the configuration file in place for the lifetime of the container.
All three listeners use loopback. For remote clients, expose only the gateway
through your authenticated TLS endpoint. Keep both model ports private.

### Verify the shared endpoint

Use this API base for chat, images and tools. The response header
`X-DSV41-Backend` identifies the replica. Check routing across several
requests, then verify that the streaming response ends with `[DONE]`.

```bash
export API_BASE=http://127.0.0.1:18086/v1
curl -fsS "${API_BASE%/v1}/health"
for i in 1 2 3 4; do
  curl -fsS -D - -o /dev/null "$API_BASE/models" | grep -i '^x-dsv41-backend:'
done
curl -fsS -N "$API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"What is 17 plus 25? Reply with only the number."}],"temperature":0,"max_tokens":256,"stream":true,"chat_template_kwargs":{"thinking":false}}'
```

On December 18 we tested the two TP4 instances together with HAProxy 2.8.33.
All eight chat requests succeeded, four per replica, including streamed
responses. Chart reading, automatic tool selection and streaming tool calls
also passed through the gateway. After stopping replica A and waiting for
the health checks, all six model queries and a new streamed chat request
succeeded on replica B. This checks routing and failover for new requests.

The performance table below reports one TP4 instance. To benchmark the
gateway with the same client script, set `container=dsv41-1214-a` in that
script and use `BIND_HOST=127.0.0.1`, `PORT=18086` and `GPU_IDS=0,1,2,3`.
To shut down the dual deployment, stop the gateway first, then the backends.

```bash
docker stop dsv41-1214-gateway
docker stop dsv41-1214-a dsv41-1214-b
docker rm dsv41-1214-gateway dsv41-1214-a dsv41-1214-b
```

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

We tested the December 18 image with only the checkpoint mounted on GPUs
4–7. The single-instance measurements below used the direct API after the
gateway tests ended. Separate validation workloads ran on GPUs 0–3.

Chart reading, arithmetic, standard tool calls and streaming tool calls
passed before and after the long-context checks. One request used 1,047,552
uncached input tokens and generated 1,024 tokens. A separate uncached
1,048,512-token prompt returned the exact codes placed at 10%, 50% and 90%
of its length.

At batch size 64, the scheduler recorded 254,708 decode request
positions across warmup and testing. Each had one draft token. The four
workers logged the native 128-row kernel. Draft coverage counts scheduled
drafts, independently of whether the verifier accepts them.

### ShareGPT with vLLM Bench

We ran the official `vllm bench serve` client on the same host as the service.
We excluded the first round at each concurrency and averaged the next three.

| Test setting | Value |
| --- | --- |
| Source | [ShareGPT V3 cleaned split](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca), 128 distinct prompts |
| Client | `vllm bench serve`, `openai-chat`, streaming, `/v1/chat/completions`, local host |
| Dataset mode | `custom` JSONL, fixed order, no oversampling or synthetic padding |
| Request length | Exactly 1,024 input tokens including the chat template, then 1,024 output tokens |
| Sampling | Thinking off, temperature 0, `--ignore-eos`, prefix caching disabled |
| Client concurrency | 1, 16 and 64 with 8, 32 and 128 measured requests per round, respectively |
| Repetitions | Three independent runs per point, each with one excluded warmup request |

We kept each selected user turn intact and trimmed earlier context from the
left. We sent each transcript as a single user message and reused the first N
prompts in each round. The fixed output budget measures serving performance.

| Input tokens | Output tokens | Concurrency | Successful requests | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,024 | 1 | 24/24 | 254.634 | 509.268 | 148.630 | 3.790 |
| 1,024 | 1,024 | 16 | 96/96 | 917.887 | 1,835.773 | 630.857 | 16.226 |
| 1,024 | 1,024 | 64 | 384/384 | 1,290.117 | 2,580.234 | 1,696.086 | 46.022 |

[Download the results and latency percentiles (CSV)](vllm-results.csv).
All 504 measured ShareGPT requests completed with the specified token counts.
The table and CSV average three runs, including each run's P99 where available.
Total throughput counts both input and generated tokens. TTFT includes queueing.
TPOT measures time per output token after the first. With speculative decoding,
a stream event can contain several tokens, so vLLM's reported ITL can differ
from TPOT. Small sample sizes limit interpretation of P99.

[Earlier ShareGPT results](https://github.com/NJROCmLab/ROCmAtlas/blob/7be5ecf42566b3ca60e40b130c6bc7903ec1d0a5/Instinct/MI308X/dsv4.1-flash-1214/vllm.md#sharegpt-with-vllm-bench) used a 16-sequence limit and a different draft schedule.

<details>
<summary>Prepare the ShareGPT inputs and reproduce all three measurements</summary>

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

for size in (1024,):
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
                if len(texts) == 128:
                    break
    assert len(texts) == 128
PYTHON
dataset=ShareGPT_V3_unfiltered_cleaned_split.json
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218
mkdir -p sharegpt-inputs
docker run --rm -i --network none --cpus 2 --user "$(id -u):$(id -g)" \
  -v "$PWD/$dataset:/data/sharegpt.json:ro" \
  -v "$model_dir/tokenizer.json:/data/tokenizer.json:ro" \
  -v "$PWD/sharegpt-inputs:/out" -w /out --entrypoint python3 "$image" \
  - /data/sharegpt.json /data/tokenizer.json < prepare_sharegpt.py
echo "8ca5a0eb15423b70047881ac030ce90427233d2e94c8b0f859ab46f38533a766  sharegpt-inputs/1024.jsonl" | sha256sum -c -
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
for length in 1024; do
  docker cp "sharegpt-inputs/$length.jsonl" "$container:$work/$length.jsonl"
  for r in 1 2 3 4; do  # Exclude round 1 from the averages.
    for c in 64 16 1; do
      n=$((2*c))
      if [ "$c" = 1 ]; then n=8; fi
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

## Earlier local accuracy checks

On Dec 16, before repackaging, we ran the full GSM8K test split twice on the
same four GPUs and weights. Both runs used five examples in a single user
message, thinking off, temperature 0, concurrency 8 and a 1,024-token output
limit. We scored the first response using the last numeric string
(`lm_eval` flexible extraction). No answers were retried or truncated.

| Configuration | Correct / total | Accuracy | Output tok/s across the run |
| --- | ---: | ---: | ---: |
| DSpark 5/3/1 (December 16) | 1,281 / 1,319 | 97.12% | 419.0 |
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
