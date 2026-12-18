# DeepSeek-V4.1-Flash-1214 — vLLM on MI308X

**Configuration:** FP4 expert / FP8 weights · FP8 KV/index cache · TP4 or TP8 · DSpark 3/3/1/1

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 4 or 8 × AMD Instinct MI308X, gfx942, 80 active CUs, approximately 192 GiB per GPU |
| Host | Ubuntu 24.04.4, Linux 6.8.0-149-generic, amdgpu 7.2.3.31700100 |
| Container | Ubuntu 22.04.5, ROCm 10.0.0, HIP 7.15.26333 |
| Model | [DeepSeek-V4.1-Flash-1214](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214), original FP4 expert / FP8 checkpoint |
| Docker Hub image | `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218` |
| Runtime | vLLM `0.34.0+rocm100`, PyTorch `2.13.0+rocm10.0.0`, Python 3.12.16, Triton `3.8.0+git669b31ac`, FlyDSL 0.4.2 |
| Compute | BF16 with AITER Triton MXFP4 MoE |
| Parallelism | One TP4 instance, one TP8 instance, or two TP4 instances behind HAProxy |
| Cache | FP8 MLA KV and FP8 indexer KV, prefix caching disabled |
| Speculative decoding | DSpark, 3 draft tokens for batches of 1–8 requests and 1 for 9–64 |
| Context / scheduling | 1,048,576 tokens including output, 12,288 tokens per batch, 64 sequences |
| Multimodal | Up to four images per request, automatic and streaming tool calls, reasoning parser |
| Registry digest | `sha256:e3f2b4658e172968fdc2e95f65525382f749e3afbf45a54336f110a00106b9d1` |
| Image ID (config digest) | `sha256:9700a4020952d8b2019cd80e04f3f89aa293f31cb3d92f4e15517ba6e8ebffb3` |

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218
```

## Start the service

Download the [1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
separately. Replace `/path/to/DeepSeek-V4.1-Flash-1214` with your local checkpoint directory. Choose one layout.

### Four GPUs with one TP4 instance

```bash
docker run -d --name dsv41-vllm-tp4-1214 --init \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v "/path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro" \
  --entrypoint /opt/dsv41/tp4/serve docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218 \
  /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --host 127.0.0.1 --port 18086 --tensor-parallel-size 4 \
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

### Eight GPUs with one TP8 instance

```bash
docker run -d --name dsv41-vllm-tp8-1214 --init \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -v "/path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro" \
  --entrypoint /opt/dsv41/tp4/serve docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218 \
  /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --host 127.0.0.1 --port 18086 --tensor-parallel-size 8 \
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

### Eight GPUs with two TP4 instances

```text
                              +-- replica_a  127.0.0.1:18089  GPUs 0-3
client --> HAProxy :18086 ----+
                              +-- replica_b  127.0.0.1:18087  GPUs 4-7
```

| Instance | GPUs | Local OpenAI API | Parallelism |
| --- | --- | --- | --- |
| A | 0,1,2,3 | `http://127.0.0.1:18089/v1` | TP4 |
| B | 4,5,6,7 | `http://127.0.0.1:18087/v1` | TP4 |

#### Instance A · GPUs 0–3

```bash
docker run -d --name dsv41-1214-a --init \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v "/path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro" \
  --entrypoint /opt/dsv41/tp4/serve docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218 \
  /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --host 127.0.0.1 --port 18089 --tensor-parallel-size 4 \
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

#### Instance B · GPUs 4–7

```bash
docker run -d --name dsv41-1214-b --init \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=4,5,6,7 \
  -v "/path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro" \
  --entrypoint /opt/dsv41/tp4/serve docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218 \
  /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name DeepSeek-V4.1-Flash-1214 --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --host 127.0.0.1 --port 18087 --tensor-parallel-size 4 \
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

Wait for both health checks to return HTTP 200.

```bash
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18089/health
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18087/health
```

#### Start the HAProxy gateway

Keep port 18086 free. Save the following file as `haproxy.cfg` in the working directory.

```haproxy
global
    maxconn 2048
    nbthread 2

defaults
    mode http
    option http-no-delay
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
```

```bash
docker run -d --name dsv41-1214-gateway --network host \
  -v "$PWD/haproxy.cfg:/usr/local/etc/haproxy/haproxy.cfg:ro" \
  haproxy:2.8-alpine haproxy -W -db -f /usr/local/etc/haproxy/haproxy.cfg
```

#### Verify the shared endpoint

```bash
export API_BASE=http://127.0.0.1:18086/v1
for i in 1 2 3 4; do
  curl -fsS -D - -o /dev/null "$API_BASE/models" | grep -i '^x-dsv41-backend:'
done
```

### Check the service

Run these checks against the selected layout.

```bash
export API_BASE=http://127.0.0.1:18086/v1
curl -fsS "${API_BASE%/v1}/health"
curl -fsS "$API_BASE/models"
curl --fail "$API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"What is 17 plus 25? Reply with only the number."}],"temperature":0,"max_tokens":256,"stream":false,"chat_template_kwargs":{"thinking":false}}'
```

<details>
<summary>Image and tool requests</summary>

```bash
image_file=/path/to/image.png
docker run --rm -i --network host -e API_BASE -v "$image_file:/input.png:ro" \
  --entrypoint python3 docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-20261218 - /input.png <<'PYTHON'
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

</details>

### Stop the service

One TP4 instance

```bash
docker stop dsv41-vllm-tp4-1214
docker rm dsv41-vllm-tp4-1214
```

One TP8 instance

```bash
docker stop dsv41-vllm-tp8-1214
docker rm dsv41-vllm-tp8-1214
```

Two instances with HAProxy

```bash
docker stop dsv41-1214-gateway
docker stop dsv41-1214-a dsv41-1214-b
docker rm dsv41-1214-gateway dsv41-1214-a dsv41-1214-b
```

## Performance results

[TP4 and TP8 results](vllm-results.csv)

### One TP4 instance

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | 2026-12-18, vLLM 0.34.0+rocm100, one TP4 instance on four MI308X GPUs, direct API |
| Placement | GPUs 4–7, CPUs 96–191 and 288–383, NUMA node 1. GPUs 0–3 ran separate validation workloads. |
| Source | [ShareGPT V3 cleaned split](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca), 128 distinct prompts |
| Client | `vllm bench serve`, `openai-chat`, streaming, `/v1/chat/completions`, local host |
| Dataset mode | `custom` JSONL, fixed order, no oversampling or synthetic padding |
| Request length | Exactly 1,024 input tokens including the chat template, then 1,024 output tokens |
| Sampling | Thinking off, temperature 0, `--ignore-eos`, prefix caching disabled |
| Client concurrency | 1, 16 and 64 with 8, 32 and 128 measured requests per round, respectively |
| Requests / rounds | First N prompts in file order, three measured rounds, 504 successful requests, zero failures |
| Warmups | One excluded round per concurrency and one excluded warmup request per run |
| Metrics | Output tok/s counts generated tokens. Total tok/s includes input. TTFT includes queueing. TPOT excludes the first token. ITL measures streamed intervals. E2E covers the full request. |
| Aggregation | Arithmetic mean of three runs for each metric, including per-run P99 values. Latencies in ms. |
| Validation | Exact token counts and nonempty outputs. Answer accuracy and repetition rates were not scored. |

| Input tokens | Output tokens | Concurrency | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,024 | 1 | 254.634 | 509.268 | 148.630 | 3.790 |
| 1,024 | 1,024 | 16 | 917.887 | 1,835.773 | 630.857 | 16.226 |
| 1,024 | 1,024 | 64 | 1,290.117 | 2,580.234 | 1,696.086 | 46.022 |

### One TP8 instance

Eight MI308X GPUs (0–7), direct API, 2026-12-18. The same ShareGPT workload and aggregation were used for 504 successful requests with zero failures.

| Input tokens | Output tokens | Concurrency | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,024 | 1 | 301.323 | 602.647 | 149.606 | 3.174 |
| 1,024 | 1,024 | 16 | 1,205.591 | 2,411.183 | 525.396 | 12.244 |
| 1,024 | 1,024 | 64 | 1,699.685 | 3,399.371 | 1,334.584 | 34.675 |

### Two TP4 instances with HAProxy

Eight MI308X GPUs (0–3 and 4–7), one ShareGPT client through HAProxy, 2026-12-18. Concurrency and throughput cover both instances together. All 504 measured requests succeeded.

| Input tokens | Output tokens | Concurrency | Output tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,024 | 1 | 268.803 | 537.606 | 149.738 | 3.579 |
| 1,024 | 1,024 | 16 | 1,450.798 | 2,901.597 | 415.391 | 10.000 |
| 1,024 | 1,024 | 64 | 2,237.681 | 4,475.361 | 1,003.438 | 26.353 |

<details>
<summary>Reproduce the ShareGPT benchmark with the deployment image</summary>

Keep the selected layout running on port 18086. Set `container` in the benchmark script to `dsv41-vllm-tp4-1214` for TP4, `dsv41-vllm-tp8-1214` for TP8 or `dsv41-1214-b` for the HAProxy layout. For either eight-GPU layout, export `GPU_IDS=0,1,2,3,4,5,6,7`. Set `model_dir` to the checkpoint directory and run the commands in an empty working directory.

```bash
set -eu
model_dir=/path/to/DeepSeek-V4.1-Flash-1214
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
    for row in rows:
        yield row['id'].rsplit('_', 1)[0], row['conversations']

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
        --base-url "http://127.0.0.1:${PORT:-18086}" \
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
      docker exec -i "$container" python3 - "$work/$f" "$n" "$length" <<'PY'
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

## Limitations and troubleshooting

- The 1,048,576-token limit includes input and output. The full-window check used 1,047,552 uncached input tokens and 1,024 generated tokens.
- Keep the backend ports private. Use an authenticated TLS endpoint for remote access.
- If HAProxy returns HTTP 503, check both backend health endpoints and container logs. New requests can use a healthy replica. Restart interrupted streams on the client.

[Back to MI308X](../README.md)
