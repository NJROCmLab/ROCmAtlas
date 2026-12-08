# DeepSeek-V4.1-Flash-1017 — Native ATOM on MI308X

Serve the original DeepSeek-V4.1-Flash-1017 checkpoint on four MI308X GPUs
with native ATOM, TP4 and DSpark23. The optimization files are bundled in the
deployment image; only the model and writable runtime directories are mounted.

## Environment

| Item | Configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, 80 active CUs and approximately 192 GiB per GPU |
| Deployment image | `docker.io/rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261204` |
| Docker image ID | `sha256:3c7fdc7824407c9cc623f48368aac9440b0abd58b27cec150e9526e43d1392f0` |
| Registry manifest digest | `sha256:61aa4e1def5820cce4b077d476068064afcd35e170e0dc764d415c043d34ae38` |
| Framework | Native ATOM `0.1.10.dev73+ge5b74bc86`; source revision `e5b74bc86f94ef6f2504cb8641b699790baa1d62` |
| Container runtime | ROCm 7.2.4, PyTorch 2.10.0, Python 3.12; retain bundled AITER and dependencies |
| Checkpoint | `DeepseekV41ForCausalLM` / `deepseek_v41`; original FP4 routed-expert and FP8 weight storage, BF16 model dtype |
| Compute/cache | gfx942-compatible fallback kernels; BF16 KV and FP8 index cache; no additional online PTPC conversion |
| Serving | TP4 / DP1, DSpark23, prefix caching disabled |
| Capacity | Context 262144, maximum sequences 256, batch-token limit 12288, memory utilization 0.95 |
| Graph | `FULL`, level 0, capture sizes `[1,2,3,4,5,6,7,8,12,16,24,32]` |
| Historical hardware settings | AUTO performance mode, PTL enabled with `VECTOR,F8`; the deployment script does not change hardware settings |

The exported native-ATOM aggregates do not fully record the historical host
OS/kernel/driver tuple. Check compatibility with the pinned container on the
deployment host. The checkpoint is identified by model name, architecture,
configuration/tokenizer metadata and shard sizes; no upstream revision or
complete weight-content checksum is established by these records.

MI308X has no native MXFP4 arithmetic. FP4 checkpoint storage is distinct from
the compute type selected by the runtime. This is an optimized ATOM runtime,
not an unmodified upstream-default deployment or an all-BF16 checkpoint.

The image retains the measured recipe's MoE/loader paths and environment,
including `ATOM_DSPARK_OUTPUT_PATTERN=1`, `ATOM_USE_TRITON_MOE_A4W4=1` and
`ATOM_DSPARK_FUSED_CTX_KV=1`. Its three Python overrides and GEMM configuration
are already installed. Do not add an online quantization configuration when
reproducing this method.

## Pull the image

The image is available from [Docker Hub](https://hub.docker.com/r/rocmatlas/rocm_atom/tags?name=gfx942-atom-dsv41-1017-20261204).
The original image was verified on 2026-12-04; the new registry tag retains the same manifest and image ID.
The registry manifest digest and Docker image ID above identify different objects.

```bash
docker pull rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261204
```

The image uses `/opt/venv/bin/python3` and `/app/ATOM`. Model weights are not
included. The image was rebuilt and its optimization-file contents verified on
2026-12-04 without a GPU workload. No new GPU performance result is attributed
to that packaging operation.

## Start the service

Reserve four idle GPUs and ports 18597/18598. Set the model directory, a fresh
writable result directory, and the four GPU indices assigned to this deployment.
Inspect `amd-smi list` and the GPU process inventory before starting; do not
reuse GPUs or ports occupied by another service. The image includes the runtime
and optimization files; it does not include the model weights.

```bash
set -euo pipefail
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export RESULT_DIR=/path/to/results/dsv41-1017
export GPU_IDS='0,1,2,3'  # Replace with the four reserved GPU indices.

MODEL_DIR=$(realpath -m -- "$MODEL_DIR")
RESULT_DIR=$(realpath -m -- "$RESULT_DIR")
[[ "$MODEL_DIR$RESULT_DIR" != *:* && "$MODEL_DIR$RESULT_DIR" != *$'\n'* ]]
image=docker.io/rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261204
expected_image=sha256:3c7fdc7824407c9cc623f48368aac9440b0abd58b27cec150e9526e43d1392f0

[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/model.safetensors.index.json" ]]
[[ "$(docker image inspect "$image" --format '{{.Id}}')" == "$expected_image" ]]
GPU_IDS=$(python3 - "$GPU_IDS" <<'PYCODE'
import re, sys
ids = [x for x in re.split(r'[,\s]+', sys.argv[1].strip()) if x]
if len(ids) != 4 or any(not x.isdigit() for x in ids) or len(set(map(int, ids))) != 4:
    raise SystemExit('GPU_IDS must contain four distinct nonnegative indices')
print(','.join(str(int(x)) for x in ids))
PYCODE
)
IFS=',' read -r -a gpu_ids <<< "$GPU_IDS"
amd-smi process --gpu "${gpu_ids[@]}" --json | python3 -c '
import json, sys
rows = json.load(sys.stdin)
if {str(r.get("gpu")) for r in rows} != set(sys.argv[1:]):
    raise SystemExit("Cannot verify GPU process inventory")
if any(r.get("process_list") != [{"process_info": "No running processes detected"}] for r in rows):
    raise SystemExit("A selected GPU is busy")
' "${gpu_ids[@]}"
python3 -c 'import socket
for port in (18597, 18598):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))'

mkdir -p "$RESULT_DIR"/{traces,audit,cache/jit,cache/triton,cache/engram,cache/flydsl}
docker run -d --name atom-dsv41-1017-native \
  --network host --ipc host --group-add video --security-opt label=disable \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:524288 \
  --ulimit stack=67108864:67108864 --device /dev/kfd --device /dev/dri \
  -e HIP_VISIBLE_DEVICES="$GPU_IDS" \
  -v "$MODEL_DIR:/models/DeepSeek-V4.1-Flash-1017:ro" \
  -v "$RESULT_DIR/traces:/traces:rw" \
  -v "$RESULT_DIR/audit:/native-audit:rw" \
  -v "$RESULT_DIR/cache/jit:/root/.aiter/aiter-jit:rw" \
  -v "$RESULT_DIR/cache/triton:/triton-cache:rw" \
  -v "$RESULT_DIR/cache/engram:/root/.cache/atom/engram:rw" \
  -v "$RESULT_DIR/cache/flydsl:/app/aiter-test/aiter/jit/flydsl_cache:rw" \
  --entrypoint /usr/bin/env "$image" -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
  /opt/venv/bin/python3 -u -m atom.entrypoints.openai_server \
  --model /models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name DeepSeek-V4.1-Flash-1017 \
  --host 127.0.0.1 --server-port 18597 --port 18598 \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --kv-cache-dtype bf16 --index-cache-dtype fp8 \
  --max-model-len 262144 --max-num-batched-tokens 12288 --max-num-seqs 256 \
  --gpu-memory-utilization 0.95 --level 0 --cudagraph-mode FULL \
  --cudagraph-capture-sizes '[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32]' \
  --torch-profiler-dir /traces --method dspark --num-speculative-tokens 23 \
  --disable-uvicorn-access-log --timeout-keep-alive 120 --no-enable_prefix_caching
```

The image inherits its bundled settings, while the command clears inherited
`ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` and uses the explicitly
selected `HIP_VISIBLE_DEVICES`. Choose a fresh result directory; Docker refuses
an existing container with the same name. Verify the device reservation and
availability again if the host is shared.

Readiness and a separate functional check:

```bash
docker logs -f atom-dsv41-1017-native
curl --fail http://127.0.0.1:18597/health
curl --fail http://127.0.0.1:18597/v1/models
curl --fail http://127.0.0.1:18597/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25?"}],"temperature":0,"max_tokens":256,"stream":false}'
```

Stop only the container created for this deployment:

```bash
docker stop --timeout 120 atom-dsv41-1017-native
```

## Performance results

[native-atom-results.csv](native-atom-results.csv) contains two historical
configurations measured on 2026-12-02. The deployment instructions above use
the original-weights configuration. The rejected derived configuration is
included to record its performance and validation outcome, not as a deployment
recommendation.

| Configuration | Output throughput | Mean / P50 TTFT | Validation |
| --- | ---: | ---: | --- |
| Original weights, six GEMM tuning additions | 223.867 tok/s | 560.701 / 560.845 ms | 60 fixed-length outputs and 20 natural outputs matched the reference within the tested scope |
| S122 derived configuration | 303.505 tok/s | 405.292 / 405.079 ms | Rejected for a new critical business/source contradiction |

S122 used a **different runtime and precision recipe**: the original checkpoint
was loaded with expert-only online PTPC FP8 conversion
(`{"layer_quant_config":{"*.ffn.experts*":"ptpc_fp8"}}`) and private routed-expert
optimizations. It retained BF16 KV and FP8 index cache, but used DSpark5,
maximum sequences 32, context 262144, batch-token limit 12288 and capture
sizes `[1,2,4,8,16,32]`. Its pinned image was
`sha256:91369e9dfa5e3e2cdf7d299b40e028a34904ec9fbdb28acd836509f86cad4c08`,
with ATOM revision `cccc96a039c0936a0dfe2516245fea5e3305c346` and the ROCm
7.2.4 / PyTorch 2.10.0 stack. Those rejected private optimizations are not
the original-weights image described above. No S122 deployment is recommended
or provided here.

Both performance rows use C1, three rounds of 20 frozen business requests,
actual prompt lengths 8193–8195, output length 1024, temperature 0, top-p 1,
streaming, and `ignore_eos=True`. One excluded warmup request preceded the
first round. No explicit request seed was recorded. Prefix-cache tokens were
zero. Pooled throughput divides actual completion tokens by the sum of all
three complete request windows, including prefill and response completion;
it is not the inverse of median TPOT. E2E and latency columns use milliseconds.

The original-weights result is one cold-start performance measurement. Its
20-request natural-output check comes from the preceding run of the same
runtime/configuration. Output matching on these samples does not prove general
mathematical equivalence or a new GSM8K result.

S122 passed a separate paired GSM8K non-inferiority check (1281/1319 versus
1282/1319; lower 95% accuracy-difference bound approximately -0.455 percentage
points). It nevertheless introduced a critical source-grounding error in a
business answer, so it was not promoted. Request success is not semantic
correctness.

## Diagnostic benchmark

For a new random-input diagnostic, after readiness:

```bash
docker exec "$(cat "$RESULT_DIR/container.id")" /opt/venv/bin/python3 \
  -m atom.benchmarks.benchmark_serving \
  --model DeepSeek-V4.1-Flash-1017 --backend vllm \
  --base-url http://127.0.0.1:18597 --endpoint /v1/completions \
  --tokenizer /models/DeepSeek-V4.1-Flash-1017 --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
  --num-prompts 60 --num-warmups 1 --max-concurrency 1 \
  --request-rate inf --ignore-eos --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el
```

This random diagnostic is **not** a reproduction of the frozen business CSV.
Its client and prompt set differ. The frozen business prompts and raw generated
text are not included in this repository; strict reproduction requires the
same externally supplied request set, client, sampling and timing windows.

## Limitations and troubleshooting

- No configuration here has passed the complete delivery gate: C1 1K >301
  tok/s, C1 2K >=300 tok/s, mean and P50 TTFT <500 ms in every round and pooled,
  business quality, and two independent cold starts on one configuration.
- The packaged original-weights runtime misses the 1K performance thresholds.
  This guide makes no 300 tok/s delivery promise.
- A live compute process or an occupied port must be resolved through resource
  handover. Use `GPU_IDS` to select four reserved GPUs; no UUID or render-node
  configuration is required. The helper does not stop other workloads or change clocks.
- Context/concurrency settings describe the configured runtime. The CSV only
  validates the measured 8K/C1 workload, not the full configured capacity.
- See [vLLM measurements](vllm.md) for a separate runtime. KV precision,
  speculative budget, container stack and actual prompt-token counts differ;
  do not treat the two CSVs as a controlled framework A/B.

[Back to MI308X](../README.md)
