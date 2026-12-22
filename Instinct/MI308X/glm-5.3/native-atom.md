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
| [Docker Hub](https://hub.docker.com/r/rocmatlas/rocm_atom/tags?name=gfx942-atom-glm53-20261222) | `docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261222` |
| Registry manifest digest | `sha256:25dc9eb391f4598a08ba5a77a7f6429d4a89e2eae707626cb2637d76fb3f5bda` |
| Docker image ID | `sha256:c2ad73d01d3efca7f0032b7f53a7fddb931677f9d71e033e9567ca85f6e0201f` |

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261222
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

Reserve eight GPUs and free ports 8000 and 18119. Docker needs access to KFD and DRI devices. This image also serves [GLM-5.3-Flash](../glm-5.3-flash/native-atom.md). For the full model, keep both the working directory and `PYTHONPATH` set to `/opt/ATOM-opt`. Online FP8 quantization excludes the output head, token embeddings and MoE gates.

```bash
mkdir -p "$RESULT_DIR"
docker run -d --init --name glm53-atom --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ulimit memlock=-1 --ulimit nofile=65536:524288 \
  -e HIP_VISIBLE_DEVICES="${GPUS:-0,1,2,3,4,5,6,7}" \
  -e PYTHONPATH=/opt/ATOM-opt -e AITER_BYPASS_TUNE_CONFIG=1 \
  -v "$MODEL_DIR:/data/models/GLM-5.3:ro" -v "$RESULT_DIR:/data/results" \
  -w /opt/ATOM-opt --entrypoint /opt/venv/bin/python \
  docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261222 \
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

Allow time for weight loading and graph capture. Check readiness and confirm that the model list includes `GLM-5.3`.

```bash
docker logs --tail 40 glm53-atom
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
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

## Performance results

[Download the 18 measured scenarios](native-atom-results.csv). All measurements used the published runtime and a single MI308X host on December 18, 2026 (UTC+8).

| Test setting | Value |
| --- | --- |
| Client | Bundled ATOM benchmark, OpenAI completions endpoint. The client uses the `vllm` protocol adapter with the native ATOM server. |
| Workload | Random prompts, range ratio 1.0, seed 0, unlimited request rate, EOS ignored. Temperature 0, prefix caching disabled. |
| Input / output | Exact input lengths in the CSV, 1,024 generated tokens per request |
| Main sweep | TP8, C1 and C8 at the same nine input lengths from 1,000 to 128,000 tokens. Three rounds per point, each with 10 requests and 5 warmups at C1, 80 requests and 40 warmups at C8. |
| Aggregation | Arithmetic mean of each client metric over three rounds, including the three per-round P99s. |
| Coverage | 2,430 measured requests across 54 runs. All requests completed without reported errors. |
| Units | Aggregate output and total input-plus-output throughput in tokens/s. TTFT, TPOT, ITL and end-to-end latency in ms. Streamed chunks can contain multiple tokens, so ITL can differ from TPOT. |

## Limitations and troubleshooting

- For latency-sensitive requests, check TTFT before raising concurrency. At 32,000 input tokens, P99 TTFT rose from 7.76 s at C1 to 59.07 s at C8. At C8, P99 TTFT reached 184.49 s at 64,000 input tokens and 617.00 s at 128,000.
- The context limit and slot count are configuration values. The sweep covered C1 and C8. Higher concurrency and sustained production load remain untested. The random workload did not assess answer quality or repetition.
- If startup fails, confirm the model architecture, device permissions, free VRAM and the working directory. Check `docker logs glm53-atom` before retrying.
- Stop this instance with `docker stop glm53-atom`. Use `docker start glm53-atom` to restart it with the same settings.
