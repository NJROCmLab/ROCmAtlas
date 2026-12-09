# GLM-5.2-FP8 — vLLM with ATOM Plugin on MI308X

**Configuration:** FP8 weights · BF16 compute · FP8 KV cache · TP8 · MTP3

Serve GLM-5.2-FP8 with vLLM, the ATOM plugin and AITER backends on eight MI308X GPUs.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 8 × AMD Instinct MI308X, TP8 |
| vLLM | `0.22.1.dev0+g0b3ba88f1.d20260711` |
| Docker Hub image | `docker.io/rocmatlas/rocm_vllm:vllm-v0.22.0-nightly_20260711-GLM5.2` |
| Model | [GLM-5.2-FP8](https://modelscope.cn/models/ZhipuAI/GLM-5.2-FP8); local path `/data/models/GLM-5.2-FP8`, `glm_moe_dsa` |
| Precision | FP8 weights and KV cache; BF16 compute dtype |
| Serving limits | Context 131072, batch-token limit 65536, max sequences 128, memory utilization 0.8 |
| Backends | AITER linear/MoE, prefix caching and chunked prefill enabled |
| Speculative decoding | MTP3 |

The image has Docker image ID `sha256:af59adf227119bdecd649e3ea5d5adbd7327d63bf1a76b6f604c03a245ff2028` and
registry manifest digest `sha256:ef7b97b0e298b9d0c066f0cad28c25c2868ea8679e0fdc0071b078603a082091`.
It retains the original filesystem layers and packages the recorded defaults.

## Pull the deployment image

Pull the deployment image from [Docker Hub](https://hub.docker.com/r/rocmatlas/rocm_vllm/tags?name=vllm-v0.22.0-nightly_20260711-GLM5.2)
before starting the service:

```bash
docker pull rocmatlas/rocm_vllm:vllm-v0.22.0-nightly_20260711-GLM5.2
```

## Start the service

Set `model_root` to the host directory containing `GLM-5.2-FP8/`.
Reserve eight GPUs and port 8000, then run in Bash.

```bash
model_root=/path/to/models
export image='docker.io/rocmatlas/rocm_vllm:vllm-v0.22.0-nightly_20260711-GLM5.2'

docker run -d --name glm52-vllm \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt seccomp=unconfined \
  -v "$model_root:/data/models:ro" --entrypoint vllm "$image" serve /data/models/GLM-5.2-FP8 \
  --served-model-name GLM-5.2-FP8 --host localhost --port 8000 \
  --trust-remote-code --kv-cache-dtype fp8 --tensor-parallel-size 8 \
  --block-size 128 --gpu-memory-utilization 0.8 \
  --max-model-len 131072 --max-num-seqs 128 --max-num-batched-tokens 65536 \
  --enable-prefix-caching --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --linear-backend aiter --moe-backend aiter \
  --tool-call-parser glm47 --enable-auto-tool-choice --reasoning-parser glm45 \
  --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 \
  --chat-template-content-format openai
```

Watch `docker logs -f glm52-vllm` for application readiness. Then verify:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.2-FP8","messages":[{"role":"user","content":"Reply with exactly GLM52 OK."}],"max_tokens":256,"temperature":0,"stream":false}'
```

Stop only your own container with `docker stop glm52-vllm`, then
`docker rm glm52-vllm`.

## Performance results

The image now includes the deployment defaults; its filesystem layers match
the image used previously. These results are historical measurements, and the
updated image configuration has not been independently GPU-tested.

[vllm-atom-results.csv](vllm-atom-results.csv) contains 21 test points,
with 1520 successful requests and zero failures across the recorded points.

| Test setting | Value |
| --- | --- |
| API / backend | `/v1/completions`, vLLM |
| Input lengths | Requested decimal 1000, 3000, 8000, 12000, 16000, 32000, 64000, 128000 |
| Output length | Requested 1024 |
| Completed concurrency points | C1 and C8: all eight lengths; C16: first five lengths |
| Requests per point | `min(concurrency * 10, 256)` |
| Request rate / seed | 8 requests/s / 12345 |
| Speculative decoding | Not recorded for these measurements |
| Warmups / sampling behavior | Zero warmups; `random_range_ratio=0.0`; `ignore_eos=False` |

The CSV records requested input/output lengths, latency in milliseconds and
throughput in tokens/s. Total throughput includes input and output tokens.

[Back to MI308X](../README.md)
