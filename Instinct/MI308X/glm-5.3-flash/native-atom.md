# GLM-5.3-Flash — Native ATOM on MI308X

**Configuration:** FP8 weights · BF16 KV and index caches · TP8 · MTP3

Serve the 45-layer text backbone on eight GPUs. At 1,000 input and 1,024 output tokens, the server delivered 225.39 output tokens/s for one client and 1,200.51 aggregate output tokens/s at concurrency eight.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | One host with 8 × AMD Instinct MI308X (gfx942), approximately 192 GiB each, XGMI |
| Host | Ubuntu 24.04.4 LTS, Linux 6.8.0-147-generic, amdgpu 7.2.3.31700100 |
| Software | PyTorch 2.10.0+rocm7.2.4.git3d3aa833, HIP 7.2.53211, Transformers 5.16.1, Native ATOM in `/opt/ATOM-flash`, AITER in `/app/aiter-test` |
| Model | [ZhipuAI/GLM-5.3-Flash](https://modelscope.cn/models/ZhipuAI/GLM-5.3-Flash), `Glm5NextForConditionalGeneration`, FP8 checkpoint, BF16 KV and index caches. Per-operator compute precision was not independently recorded. |
| Runtime | TP8, three MTP draft tokens, block size 16, 32,768 batched tokens, fixed 8,192-token prefill chunks, eight sequence slots |
| [Docker Hub](https://hub.docker.com/r/rocmatlas/rocm_atom/tags?name=gfx942-atom-glm53-20261222) | `docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261222` |
| Registry manifest digest | `sha256:25dc9eb391f4598a08ba5a77a7f6429d4a89e2eae707626cb2637d76fb3f5bda` |
| Docker image ID | `sha256:c2ad73d01d3efca7f0032b7f53a7fddb931677f9d71e033e9567ca85f6e0201f` |

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261222
```

## Start the service

The image requires separate weights. Download the trusted checkpoint into an empty directory or point `MODEL_DIR` at an existing copy and skip the download. The tested revision was `master`. The hashes identify the configuration and shard map only. The immutable revision and full weight hashes are unavailable.

```bash
export MODEL_DIR="${MODEL_DIR:-$HOME/models/GLM-5.3-Flash}"
export RESULT_DIR="${RESULT_DIR:-$HOME/results/glm-5.3-flash}"
modelscope download --model ZhipuAI/GLM-5.3-Flash --local_dir "$MODEL_DIR"
(
  cd "$MODEL_DIR" || exit 1
  sha256sum -c <<'HASHES'
bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f  config.json
3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05  model.safetensors.index.json
HASHES
)
```

This image also serves [GLM-5.3](../glm-5.3/native-atom.md). For Flash, keep both the working directory and `PYTHONPATH` set to `/opt/ATOM-flash` to select the Flash scheduler and MTP implementation. Reserve eight GPUs and free ports 18118 and 18119. The API listens on loopback.

```bash
mkdir -p "$RESULT_DIR"
docker run -d --init --name glm53flash-atom --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ulimit memlock=-1 --ulimit nofile=65536:524288 --shm-size 128g \
  -e HIP_VISIBLE_DEVICES="${GPUS:-0,1,2,3,4,5,6,7}" \
  -e PYTHONPATH=/opt/ATOM-flash -e GLM53_LONG_LIMIT=3 -e ATOM_GLM53_ADAPTIVE_PREFILL=0 \
  -v "$MODEL_DIR:/data/models/GLM-5.3-Flash:ro" -v "$RESULT_DIR:/data/results" \
  -w /opt/ATOM-flash --entrypoint /opt/venv/bin/python \
  docker.io/rocmatlas/rocm_atom:gfx942-atom-glm53-20261222 \
  -m atom.entrypoints.openai_server \
  --model /data/models/GLM-5.3-Flash --served-model-name GLM-5.3-Flash \
  --host 127.0.0.1 --server-port 18118 --port 18119 --trust-remote-code \
  --tensor-parallel-size 8 --kv-cache-dtype bf16 --index-cache-dtype bf16 \
  --block-size 16 --max-model-len 1048576 --max-num-batched-tokens 32768 \
  --long-prefill-token-threshold 8192 --max-num-seqs 8 --gpu-memory-utilization 0.92 \
  --cudagraph-capture-sizes '[1,2,4,8]' --num-speculative-tokens 3 --method mtp \
  --no-enable-prefix-caching
```

After weight loading and graph capture, check readiness and confirm the served model name.

```bash
docker logs --tail 40 glm53flash-atom
curl -fsS http://127.0.0.1:18118/health
curl -fsS http://127.0.0.1:18118/v1/models
```

Stop the service when finished.

```bash
docker stop glm53flash-atom
docker rm glm53flash-atom
```

## Performance results

The [Native ATOM CSV](native-atom-results.csv) covers all 18 input and concurrency combinations. All 2,430 measured requests completed with the specified input and output lengths.

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | 2026-12-22, 8 × MI308X, TP8, Native ATOM with MTP3 |
| Dataset / workload | ATOM benchmark client in the serving container, random prompts, range ratio 1.0, seed 0, streaming `/v1/completions`, unlimited request rate |
| Input / output | 1,000, 1,024, 3,000, 8,000, 12,000, 16,000, 32,000, 64,000 and 128,000 input tokens, each with 1,024 output tokens |
| Concurrency / rounds | Maximum concurrency 1 and 8 at each length, three rounds per point |
| Requests / warmups | Each round starts with a single probe. At concurrency 1, five warmups precede 10 measured requests. At concurrency 8, 40 warmups precede 80 measured requests. |
| Sampling / cache | Temperature 0, EOS ignored, prefix caching disabled |
| Throughput | Aggregate output and input-plus-output tokens/s over the measured request window, including prefill |
| Latency | Mean and p99 in ms for time to first token, time per output token, inter-chunk arrival interval (ITL) and end-to-end request time |

Each metric is the arithmetic mean of three benchmark reports, including the three independently calculated p99 values. MTP can return multiple tokens per streamed chunk. The random workload checks throughput and lengths only.

## Limitations and troubleshooting

The 1,048,576-token limit includes generated tokens. Prompts starting at 131,072 tokens share a limit of three active long requests. New long requests wait while decoding is active. All CSV inputs fall below that threshold. Only text inference was tested.

If model loading fails, verify all 62 checkpoint shards and access to the eight GPU devices.
