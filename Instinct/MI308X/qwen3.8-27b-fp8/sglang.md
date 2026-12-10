# Qwen3.8-27B-FP8 — SGLang on MI308X

**Configuration:** FP8 weights · TP1 · DSpine B16 speculative decoding

Serve Qwen3.8-27B-FP8 on one AMD Instinct MI308X GPU with SGLang and DSpine.

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Deployment image | `rocmatlas/rocm_sglang:gfx942-sglang-qwen38-27b-fp8-dspine-20261210` |
| Model | [Qwen3.8-27B-FP8](https://modelscope.cn/models/Qwen/Qwen3.8-27B-FP8) |
| Hardware / parallelism | 1 × MI308X, TP1 |
| Precision | FP8 checkpoint; AITER FP8 GEMM |
| Speculative decoding | DSpine B16; draft checkpoint and plugin included in the image |
| Serving | Context 16384, maximum running requests 1, memory fraction 0.65, radix cache disabled |

## Pull the deployment image

```bash
docker pull rocmatlas/rocm_sglang:gfx942-sglang-qwen38-27b-fp8-dspine-20261210
```

## Start the service

Set `model_dir` to the downloaded model directory and `render_device` to the
render device of the MI308X GPU selected for this service.

```bash
model_dir=/path/to/Qwen3.8-27B-FP8
render_device=/dev/dri/renderD128
image=rocmatlas/rocm_sglang:gfx942-sglang-qwen38-27b-fp8-dspine-20261210

docker run -d --name qwen38-27b-sglang \
  --network host --shm-size 8g \
  --device /dev/kfd --device "$render_device" \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' "$render_device")" \
  -e HIP_VISIBLE_DEVICES=0 \
  -v "$model_dir:/models/Qwen3.8-27B-FP8:ro" --entrypoint python "$image" \
  -u -m sglang.launch_server \
  --model-path /models/Qwen3.8-27B-FP8 --served-model-name Qwen3.8-27B-FP8 \
  --host 127.0.0.1 --port 18137 --tp-size 1 \
  --context-length 16384 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --mem-fraction-static 0.65 --disable-radix-cache \
  --attention-backend triton --fp8-gemm-backend aiter \
  --speculative-algorithm DSPINE --speculative-draft-model-path /bench-draft \
  --speculative-draft-attention-backend triton --speculative-num-draft-tokens 16
```

Check service readiness and send a request:

```bash
docker logs -f qwen38-27b-sglang
curl --fail http://127.0.0.1:18137/health
curl --fail http://127.0.0.1:18137/v1/models
curl --fail http://127.0.0.1:18137/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B-FP8","messages":[{"role":"user","content":"Hello!"}],"max_tokens":256,"temperature":0}'
```

## Performance results

| Test setting | Value |
| --- | --- |
| Hardware | 1 × MI308X, TP1 |
| Runtime | SGLang, FP8, DSpine B16, radix cache disabled |
| Dataset | ShareGPT, 1024 input tokens; dataset selection seed 42 |
| Output | 1024 tokens, `ignore_eos=true` |
| Concurrency | 1 |
| Requests / warmups | 8 measured requests and 1 warmup per round; 3 rounds |
| Request rate / sampling | Unlimited / temperature 0 |
| Benchmark | `vllm bench serve`, OpenAI completions API |

[sglang-results.csv](sglang-results.csv) contains the three recorded rounds,
including request counts, throughput, and TTFT, TPOT, ITL and end-to-end
latency metrics. The measured server used the same SGLang base and DSpine
assets packaged in the deployment image.

[Back to MI308X](../README.md)
