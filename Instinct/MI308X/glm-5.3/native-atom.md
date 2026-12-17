# GLM-5.3 — Native ATOM on MI308X

**Configuration:** FP8 weights · BF16 model dtype · FP8 KV/index caches · TP8 · MTP3

Serve the full 78-layer GLM-5.3 model on one eight-GPU host. The example binds the OpenAI-compatible API to loopback. With 1,000 input and 1,024 output tokens, the three-round averages were 185.07 output tokens/s at concurrency 1 and 751.94 aggregate output tokens/s at concurrency 8.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 8 × AMD Instinct MI308X (gfx942), approximately 192 GiB per GPU, AMD EPYC 9654 |
| Host | Ubuntu 24.04.4 LTS, Linux 6.8.0-147-generic, amdgpu 7.2.3.31700100. |
| Container | Python 3.12.3, PyTorch 2.10.0+rocm7.2.4.git3d3aa833, HIP 7.2.53211, RCCL 2.27.7, Transformers 5.16.1 |
| Runtime | Native ATOM in `/opt/ATOM-opt` with AITER in `/app/aiter-test`. The image pins both. |
| Model | [ZhipuAI/GLM-5.3 on ModelScope](https://modelscope.cn/models/ZhipuAI/GLM-5.3), `GlmMoeDsaForCausalLM`, FP8 checkpoint, BF16 model dtype |
| Parallelism | TP8, PP1, DP1, expert parallelism disabled |
| Decoding | MTP with three speculative tokens, graph sizes 1, 2, 4, 8, 16 and 32 |
| Memory | 0.92 GPU memory utilization, FP8 KV and index caches, block size 16, prefix caching disabled. Startup reported 89,635–90,497 KV blocks per rank. |
| Scheduler | 32 sequence slots, 16,384 batched tokens, 1,048,576 tokens per sequence including output |
| [Docker Hub](https://hub.docker.com/r/rocmatlas/rocm_atom/tags?name=gfx942-atom-glm53-20261218) | `docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261218` |
| Registry manifest digest | `sha256:017215f25033decb67f8d3c834368f8158c830564b4e8da1c98abc80ce538a65` |
| Docker image ID | `sha256:4ed5aa122b2e4515f80d919ac6bc3ec17c7e83860e24498a9757a4032c072297` |

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261218
```

## Start the service

Supply the weights separately. Use a trusted checkpoint because the server enables remote model code. The tested snapshot recorded the moving revision `master`. Its immutable revision and full weight hashes are unknown. The two checks below identify the configuration and shard map only. The checkpoint index lists 141 files totaling about 756 GB of tensor data.

```bash
export MODEL_DIR="${MODEL_DIR:-$HOME/models/GLM-5.3}"
export RESULT_DIR="${RESULT_DIR:-$HOME/results/glm-5.3}"
# Run this download only when preparing an empty model directory.
modelscope download --model ZhipuAI/GLM-5.3 --local_dir "$MODEL_DIR"
(
  cd "$MODEL_DIR" || exit 1
  sha256sum -c <<'HASHES'
3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69  config.json
e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf  model.safetensors.index.json
HASHES
)
```

Reserve eight GPUs and free ports 8000 and 18119. Docker needs access to KFD and DRI devices. Keep the working directory and Python path aligned so the server loads the tested ATOM implementation. Online FP8 quantization excludes the output head, token embeddings and MoE gates.

```bash
mkdir -p "$RESULT_DIR"
docker run -d --init --name glm53-atom --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ulimit memlock=-1 --ulimit nofile=65536:524288 \
  -e HIP_VISIBLE_DEVICES="${GPUS:-0,1,2,3,4,5,6,7}" \
  -e PYTHONPATH=/opt/ATOM-opt -e AITER_BYPASS_TUNE_CONFIG=1 \
  -v "$MODEL_DIR:/data/models/GLM-5.3:ro" -v "$RESULT_DIR:/data/results" \
  -w /opt/ATOM-opt --entrypoint /opt/venv/bin/python \
  docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261218 \
  -u -m atom.entrypoints.openai_server \
  --model /data/models/GLM-5.3 --served-model-name GLM-5.3 \
  --host 127.0.0.1 --server-port 8000 --port 18119 --trust-remote-code \
  --tensor-parallel-size 8 --kv-cache-dtype fp8 --index-cache-dtype fp8 \
  --block-size 16 --max-model-len 1048576 --max-num-batched-tokens 16384 \
  --max-num-seqs 32 --gpu-memory-utilization 0.92 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32]' --no-enable-prefix-caching \
  --online-quant-config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}' \
  --num-speculative-tokens 3 --method mtp
```

Allow time for weight loading and graph capture. Check readiness and confirm that the model list includes `GLM-5.3`. The chat response should return 703.

```bash
docker logs --tail 40 glm53-atom
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3","messages":[{"role":"user","content":"What is 37 times 19? Output only the integer."}],"temperature":0,"max_tokens":512}'
```

## Long-context retrieval check

Before the throughput sweep, a single streaming chat request placed three six-digit codes near 10%, 50% and 90% of a synthetic warehouse journal. The prompt asked for all three codes in order. The response matched the complete expected string after trimming surrounding whitespace.

| Test setting | Value |
| --- | --- |
| Input reported by the API | 1,047,876 tokens, including the chat template |
| Output | 88 tokens used out of 512, finish reason `stop` |
| Request | C1, temperature 0, prefix caching disabled, 0 cached tokens |
| Time to first nonempty streamed reasoning or content delta | 2166.41 s |
| Wall time | 2167.70 s |
| Exact match | 1/1 prompt, all three codes correct |

This checks retrieval at the tested positions in one prompt. It does not establish general long-context accuracy or simultaneous 1M-request capacity. The retrieval check uses a different workload from the random performance sweep.

<details>
<summary>Reproduce the single-request retrieval check</summary>

Run on the host with Python 3.12, `tokenizers==0.22.2`, `requests`, and the same exported `MODEL_DIR`. Reserve the server for this check. It can take over half an hour. The example streams the response and times the first nonempty reasoning or content delta.

```bash
python3 - <<'PY'
import hashlib
import json
import os
import random
import time
from pathlib import Path

import requests
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(str(Path(os.environ["MODEL_DIR"]) / "tokenizer.json"))
rng = random.Random(20261218)
places = "Albany Berlin Cairo Denver Edinburgh Florence Geneva Hanoi Istanbul Jakarta Kyoto Lisbon Madrid Nairobi Oslo Perth Quito Rome Seoul Tokyo Vienna Warsaw York".split()
verbs = "checked counted sorted packed unpacked moved stored inspected received".split()
items = "crates parcels books folders cartons samples baskets boxes bags packages".split()
n = 1048000
journal = "".join(
    f"On day {i}, staff in {rng.choice(places)} {rng.choice(verbs)} {rng.randrange(1,900)} {rng.choice(items)}.\n"
    for i in range(1, n // 10 + 10)
)
ids = tokenizer.encode(journal, add_special_tokens=False).ids
keys = ["ORCHID", "CYPRESS", "LANTERN"]
codes = [str(rng.randrange(100000, 1000000)) for _ in keys]
parts = ["Read the complete warehouse journal. Remember the three special verification records.\n"]
start = 0
for key, value, fraction in zip(keys, codes, [0.1, 0.5, 0.9]):
    end = int(n * fraction)
    while not tokenizer.decode([ids[end-1]]).endswith("\n"):
        end += 1
    parts.append(tokenizer.decode(ids[start:end]))
    parts.append(f"SPECIAL VERIFICATION RECORD: The verification code for {key} is {value}.\n")
    start = end
parts.append(tokenizer.decode(ids[start:n-250]))
parts.append("\nWhat are the verification codes for ORCHID, CYPRESS and LANTERN in that order? Output only the three six-digit codes separated by single spaces. Do not add labels or punctuation.")
prompt = "".join(parts)
assert hashlib.sha256(prompt.encode()).hexdigest() == "fab36eba60ab43a8895ff819db18aee1ed8f3afcf1dc4315baef9feace196a93"
body = dict(model="GLM-5.3", messages=[dict(role="user", content=prompt)],
            temperature=0, max_tokens=512, stream=True, stream_options={"include_usage": True})
text, finish, first, usage = "", None, None, {}
begin = time.monotonic()
with requests.post("http://127.0.0.1:8000/v1/chat/completions",
                   json=body, stream=True, timeout=(60, 18000)) as response:
    response.raise_for_status()
    for line in response.iter_lines(chunk_size=1):
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
                first = time.monotonic() - begin
            text += delta.get("content") or ""
            finish = choice.get("finish_reason") or finish
print(usage, finish, first, time.monotonic() - begin)
assert 1000000 <= usage["prompt_tokens"] <= 1048576 - 512
assert finish == "stop" and text.strip() == " ".join(codes)
PY
```

</details>

## Performance results

[Download the 15 measured scenarios](native-atom-results.csv). All measurements used the published runtime and a single MI308X host on December 18, 2026 (UTC+8).

| Test setting | Value |
| --- | --- |
| Client | Bundled ATOM benchmark, OpenAI completions endpoint. The client uses the `vllm` protocol adapter with the native ATOM server. |
| Workload | Random prompts, range ratio 1.0, seed 0, unlimited request rate, EOS ignored. Temperature 0, prefix caching disabled. |
| Input / output | Exact input lengths in the CSV, 1,024 generated tokens per request |
| Main sweep | TP8, C1 from 1,000 to 128,000 input tokens, C8 from 1,000 to 32,000. Three rounds per point, each with 10 requests and 5 warmups at C1, 80 requests and 40 warmups at C8. |
| Aggregation | Arithmetic mean of each client metric over three rounds, including the three per-round P99s. Each C1 round used five warmups, including the 1,024-input point. |
| Coverage | 1,710 measured requests across 45 runs. All requests completed without reported errors. |
| Units | Aggregate output and total input-plus-output throughput in tokens/s. TTFT, TPOT, ITL and end-to-end latency in ms. Streamed chunks can contain multiple tokens, so ITL can differ from TPOT. |

Run three rounds for one point. Change `INPUT` and `C` to select another row from the CSV.

```bash
INPUT=${INPUT:-1000}
C=${C:-8}
ROUNDS=3
WARMUPS=$((5*C))
for round in $(seq 1 "$ROUNDS"); do
  docker exec glm53-atom /opt/venv/bin/python -m atom.benchmarks.benchmark_serving \
    --model GLM-5.3 --backend vllm --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions --tokenizer /data/models/GLM-5.3 \
    --dataset-name random --random-input-len "$INPUT" --random-output-len 1024 \
    --random-range-ratio 1.0 --num-prompts "$((10*C))" --num-warmups "$WARMUPS" \
    --max-concurrency "$C" --request-rate inf --ignore-eos --seed 0 \
    --metric-percentiles 50,95,99 --percentile-metrics ttft,tpot,itl,e2el \
    --save-result --save-detailed --result-dir /data/results \
    --result-filename "glm53-${INPUT}-c${C}-r${round}.json"
done
```

## Limitations and troubleshooting

- For latency-sensitive requests, check TTFT before raising concurrency. At 32,000 input tokens, P99 TTFT rose from 7.76 s at C1 to 59.07 s at C8.
- The context limit and slot count are configuration values. The sweep covered C1 and C8. Higher concurrency and sustained production load remain untested. The random workload did not assess answer quality or repetition.
- If startup fails, confirm the model architecture, device permissions, free VRAM and the working directory. Check `docker logs glm53-atom` before retrying.
- Stop this instance with `docker stop glm53-atom`. Use `docker start glm53-atom` to restart it with the same settings.
