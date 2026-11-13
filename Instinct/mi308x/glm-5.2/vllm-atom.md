# GLM-5.2-FP8 — vLLM with ATOM Plugin on MI308X

Historical node3 deployment using vLLM with ATOM plugin and AITER backends.
This is a separate serving stack from [native ATOM](native-atom.md).

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware workspace | MI308X, TP8; historical exact SKU attestation is incomplete |
| vLLM | `0.22.1.dev0+g0b3ba88f1.d20260711` |
| Docker Hub image | `docker.io/rocm/atom-dev:vllm-v0.22.0-nightly_20260711-GLM5.2` |
| Current registry manifest digest | `sha256:5415d47bf7af402bfd3029a098d5cb3592f86b935b3586c62fb7c3aa16f0ab46` |
| Recorded local image ID | `sha256:16a30dd760225246987940e8ca5e977b608dfcaff670da57f6f02577e4b02408` |
| Model | `/data/models/GLM-5.2-FP8`, `glm_moe_dsa` |
| Precision | FP8 weights and KV cache; BF16 compute dtype |
| Retained August deployment | Context 131072, batch-token limit 65536, max sequences 128, memory utilization 0.8 |
| Backends | AITER linear/MoE, prefix caching and chunked prefill enabled |
| Later deployment setting | MTP3; historical startup verified, matched comparative performance matrix unavailable |

Use the matching GLM-5.2 image and model revision. The recorded image ID is not
a registry manifest digest; complete historical package/driver/source pins and
full model weight hashes were not recovered.

## Pull the deployment image

Pull the historical tag from [Docker Hub](https://hub.docker.com/r/rocm/atom-dev/tags?name=vllm-v0.22.0-nightly_20260711-GLM5.2)
before starting the service. Keep `image` set in the same Bash session:

```bash
export image='docker.io/rocm/atom-dev:vllm-v0.22.0-nightly_20260711-GLM5.2'
docker pull "$image"
docker image inspect "$image" --format '{{.Id}} {{json .RepoDigests}}'
```

The current tag's manifest digest was checked through Docker Hub metadata during
this update. The historical local image ID above was not rechecked against its
remote image config. Record both identities after pulling and verify the image
ID before treating it as the historical runtime. The native ATOM image under
`cubeforge/rocm_atom` is a separate stack and does not replace this vLLM image.

## Start the service

The following is the retained August MTP3 configuration, with an explicit served
alias and a new container name. Provision the matching image and model first,
and reserve eight GPUs and port 8000. The documented command was not retested
during repository cleanup.

```bash
model_root=/volumes/oss2/models

docker image inspect "$image" --format '{{.Id}}'

docker run -d --name glm52-vllm \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt seccomp=unconfined \
  -v "$model_root:/data/models:ro" \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e NCCL_NET_GDR_LEVEL=5 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
  -e VLLM_USE_MODELSCOPE=0 -e VLLM_NO_WEIGHT_PREFETCH=1 \
  -e AITER_USE_FLYDSL_MOE_SORTING=1 -e AITER_QUICK_REDUCE_QUANTIZATION=FP \
  -e VLLM_SKIP_EMBEDDING_SHARING=1 \
  --entrypoint vllm "$image" serve /data/models/GLM-5.2-FP8 \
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

## Available benchmark CSV

[vllm-atom-results.csv](vllm-atom-results.csv) preserves the existing July 31
summary: 21 completed points, 1520 successful requests, zero failed requests in
those completed points. The intended 56-point matrix was not completed.
This is the available earlier matrix, **not a final MTP3 performance acceptance**.
The August MTP3 startup checks do not establish a speedup over this matrix.

| Client setting | July 31 matrix |
| --- | --- |
| API / backend | `/v1/completions`, vLLM |
| Input lengths | Requested decimal 1000, 3000, 8000, 12000, 16000, 32000, 64000, 128000 |
| Output length | Requested 1024 |
| Completed concurrency points | C1 and C8: all eight lengths; C16: first five lengths |
| Requests per point | `min(concurrency * 10, 256)` |
| Request rate / seed | 8 requests/s / 12345 |
| Warmups / sampling behavior | Zero warmups; `random_range_ratio=0.0`; `ignore_eos=False` |

The CSV's lengths are requested client parameters. Latencies are milliseconds;
output throughput is generated tokens/s; total throughput includes input tokens.
Use these conditions when reading the numbers. They differ from native ATOM's
infinite offered-rate, ignore-EOS tests and cannot be compared directly.

The source summary is
`/volumes/oss2/models/bench_results_20260731_015733/benchmark_summary_glm52_atomvllm.csv`.
Its source SHA256 is
`c895f44ba2c159b4884401012fd81fd69383931333d82a2d58d9909c40b14bd3`.
The retained deployment parameters came from the August 13 MTP3 launch script
in `/volumes/oss2/models/glm52_opt_20260813/`. Original machine files remain
outside the repository. No new GPU workload or quality acceptance was run.

[Back to Instinct](../../README.md)
