# GLM-5.2-FP8 — Native ATOM on MI308X

**Configuration:** FP8 weights · BF16 compute · FP8 KV/index cache · TP8 · MTP3

Serve GLM-5.2-FP8 on eight AMD Instinct MI308X GPUs with native ATOM,
TP8 and MTP3.

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Deployment image on Docker Hub | `docker.io/rocmatlas/rocm_atom:gfx942-atom-glm52-20260828` |
| Model | [GLM-5.2-FP8](https://modelscope.cn/models/ZhipuAI/GLM-5.2-FP8); local path `/data/models/GLM-5.2-FP8`, `GlmMoeDsaForCausalLM` / `glm_moe_dsa` |
| Precision | FP8 E4M3 checkpoint, BF16 model dtype, FP8 KV/index cache |
| Published-image runtime | `/app/ATOM`, `/opt/venv/bin/python`; use the dependencies bundled in this image |
| Serving | TP8, MTP3, block size 16, prefix cache disabled |
| Memory / scheduling | GPU memory utilization 0.83, maximum sequences 512 |

The image has Docker image ID `sha256:6337103bb42e5c8974cfbcf50e3dbc59eaad50817c1e727a45402adb1715a04b` and
registry manifest digest `sha256:3c22f1147c73a3d0c34ce05cb1091869dbbc56e982a468dfd05afe70b4d42602`.
It retains the original filesystem layers and packages the recorded defaults.

## Pull the deployment image

The image is available from [Docker Hub](https://hub.docker.com/r/rocmatlas/rocm_atom/tags?name=gfx942-atom-glm52-20260828).
Pull the image:

```bash
docker pull rocmatlas/rocm_atom:gfx942-atom-glm52-20260828
```

## Start the service

Set `model_root` to the host directory containing `GLM-5.2-FP8/`, and
`result_root` to a writable output directory. Reserve eight GPUs and port 8000.
Run the launch commands in Bash.

```bash
model_root=/path/to/models
export GLM52_IMAGE='docker.io/rocmatlas/rocm_atom:gfx942-atom-glm52-20260828'
result_root=/path/to/results/glm52
mkdir -p "$result_root/atom-home"

docker run -d --name glm52-native \
  --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add CAP_SYS_ADMIN --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt label=disable \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 --ulimit nofile=65536:524288 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -v "$model_root:/data/models:ro" -v "$result_root:/data/results" --entrypoint /opt/venv/bin/python "$GLM52_IMAGE" \
  -m atom.entrypoints.openai_server \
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

### Verify and benchmark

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

The image now includes the deployment defaults; its filesystem layers match
the image used previously. These results are historical measurements, and the
updated image configuration has not been independently GPU-tested.

| Test setting | Value |
| --- | --- |
| Runtime | Native ATOM on 8 × MI308X, TP8 |
| Input lengths | 1000, 3000, 8000, 12000, 16000, 32000, 64000, 128000 tokens |
| Target output length | 1024 tokens |
| Concurrency | 1, 8, 16, 32, 64, 128, 256 |
| Measured requests per point | `min(concurrency × 10, 256)`; all recorded requests succeeded |
| Warmups per point | `min(concurrency × 5, 64)` |
| Request rate / seed | `inf` / 0 |
| Dataset and sampling | Not recorded for the published matrix |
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
