# GLM-5.2-FP8 — Native ATOM on MI308X

Serve GLM-5.2-FP8 on eight AMD Instinct MI308X GPUs with native ATOM,
TP8 and MTP3.

## Environment

| Item | Configuration |
| --- | --- |
| Deployment image on Docker Hub | `docker.io/cubeforge/rocm_atom:gfx942-atom-glm52-20260828` |
| Model | `/data/models/GLM-5.2-FP8`, `GlmMoeDsaForCausalLM` / `glm_moe_dsa` |
| Precision | FP8 E4M3 checkpoint, BF16 model dtype, FP8 KV/index cache |
| Published-image runtime | `/app/ATOM`, `/opt/venv/bin/python`; use the dependencies bundled in this image |
| Serving | TP8, MTP3, block size 16, prefix cache disabled |
| Memory / scheduling | GPU memory utilization 0.83, maximum sequences 512 |

## Pull the deployment image

The image is available from [Docker Hub](https://hub.docker.com/r/cubeforge/rocm_atom/tags?name=gfx942-atom-glm52-20260828).
Run in Bash and keep `GLM52_IMAGE` set for the launch command below:

```bash
export GLM52_IMAGE='docker.io/cubeforge/rocm_atom:gfx942-atom-glm52-20260828'
docker pull "$GLM52_IMAGE"
docker image inspect "$GLM52_IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
```

## Start the service

Set `model_root` to the host directory containing `GLM-5.2-FP8/`, and
`result_root` to a writable output directory. Reserve eight GPUs and port 8000.
Run in the same Bash session used for pulling the image.

```bash
model_root=/path/to/models
result_root=/path/to/results/glm52
mkdir -p "$result_root/atom-home"

docker image inspect "$GLM52_IMAGE" --format '{{.Id}}'

docker run -d --name glm52-native \
  --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add CAP_SYS_ADMIN --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt label=disable \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --ulimit nofile=65536:524288 \
  -e HOME=/data/results/atom-home \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e GPU_ARCHS=gfx942 \
  -e PATH=/opt/venv/bin:/root/.cargo/bin:/usr/local/go/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e PYTHONPATH=/app/ATOM \
  -e ATOM_PROFILER_MORE=0 -e AITER_BYPASS_TUNE_CONFIG=1 \
  -e AITER_LOG_LEVEL=WARNING -e AITER_QUICK_REDUCE_QUANTIZATION=INT4 \
  -e AITER_USE_FLYDSL_MOE_SORTING=1 \
  -v "$model_root:/data/models:ro" -v "$result_root:/data/results" \
  -w /app/ATOM "$GLM52_IMAGE" \
  /opt/venv/bin/python -m atom.entrypoints.openai_server \
  --model /data/models/GLM-5.2-FP8 --served-model-name GLM-5.2-FP8 \
  --host 0.0.0.0 --server-port 8000 --trust-remote-code \
  --tensor-parallel-size 8 --kv_cache_dtype fp8 --block-size 16 \
  --max-num-seqs 512 --gpu-memory-utilization 0.83 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32,64]' \
  --no-enable_prefix_caching \
  --online_quant_config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}' \
  --num-speculative-tokens 3 --method mtp
```

`AITER_QUICK_REDUCE_QUANTIZATION=INT4` is a communication setting, not INT4
model weights. Do not replace these native ATOM arguments with vLLM flags.

## Verify and benchmark

Watch `docker logs -f glm52-native` for readiness, effective cache/precision
settings, MTP initialization, and per-rank KV capacity. Then check the endpoint:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.2-FP8","messages":[{"role":"user","content":"Reply with exactly GLM52 OK."}],"max_tokens":256,"temperature":0,"stream":false}'
```

Run the 8192-token input / 1024-token output benchmark at concurrency 8:

```bash
docker exec glm52-native /opt/venv/bin/python \
  -m atom.benchmarks.benchmark_serving \
  --model GLM-5.2-FP8 --backend vllm \
  --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
  --tokenizer /data/models/GLM-5.2-FP8 --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
  --num-prompts 40 --num-warmups 1 --max-concurrency 8 \
  --request-rate inf --ignore-eos --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el
```

The client's `backend=vllm` selects the API protocol; the server is native ATOM.
Stop only your own container when finished: `docker stop glm52-native` followed
by `docker rm glm52-native`.

## Performance results

[native-atom-results.csv](native-atom-results.csv) contains 56 test points:
input lengths 1000–128000 tokens, target output length 1024, and concurrency
1/8/16/32/64/128/256. The CSV records request settings, success counts,
latencies in milliseconds and throughput in tokens/s. Total throughput includes
input and output tokens.

## Troubleshooting

- Startup kernel selection errors: keep `AITER_BYPASS_TUNE_CONFIG=1` and the
  AITER environment settings shown above.
- Model loading errors: verify that the host model directory is mounted at
  `/data/models` and contains `GLM-5.2-FP8/`.
- GPU memory errors: check free device memory, context length, concurrency and
  `--gpu-memory-utilization` before restarting the container.

[Back to MI308X](../README.md)
