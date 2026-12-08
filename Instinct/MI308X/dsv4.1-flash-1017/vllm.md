# DeepSeek-V4.1-Flash-1017 — vLLM measurements on MI308X

This page records a four-MI308X vLLM deployment and its measured performance.
It is a separate runtime from [native ATOM](native-atom.md), not a
vLLM-with-ATOM-plugin result.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, TP4 |
| vLLM distribution | `0.34.0+rocm100`; imported module reports `0.34.0` |
| Container | Image `docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-1017-20261204`; Docker ID `sha256:38a298fa0f18512c4806d3b0afb64c872588378b5f988e1edc4e1da40d493a20` |
| Container stack | PyTorch `2.13.0+rocm10.0.0`; `torch.version.hip=7.15.26333` |
| Recorded host kernel | Linux `6.8.0-147-generic`, x86_64; host distribution/driver not fully recorded in the exported result table |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017); original checkpoint, FP4 expert / FP8 weight storage |
| MoE | `aiter_triton_mxfp4_bf16` |
| Cache | `fp8_ds_mla` KV and FP8 indexer KV |
| Speculation | DSpark5, greedy draft, block rejection, adaptive verification disabled |
| Scheduling | Maximum model length 532480, batch-token limit 8192, maximum sequences 16 |
| Graph | `FULL_DECODE_ONLY`, request capture sizes `[1,2,4,8,16]` |
| Other | Prefix/extensible KV caching disabled; Engram CPU offload; `VLLM_MOE_SKIP_PADDING=1`; Mono enabled unless explicitly marked OFF |

Registry manifest digest: `sha256:f5cb63155fc4e91402ee49388a602100a12d88e2db5cc96cfca65d62df867f66`.
The image contains the measured vLLM runtime and Mono implementation; model
weights must be mounted separately. The clean ON/OFF measurements used this
runtime before publication. The updated tag sets deployment defaults and has
the same filesystem layers as that runtime.
No immutable upstream model revision or full weight-content checksum is
established by these measurements; do not assume a different checkpoint with
the same serving name is equivalent.

## Pull the deployment image

```bash
docker pull rocmatlas/rocm_vllm:gfx942-vllm-dsv41-1017-20261204
```

## Start the service

Reserve four idle GPUs, set `model_dir`, and use the device indices assigned
on that machine:

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
image=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-dsv41-1017-20261204

docker run -d --name dsv41-vllm-tp4 \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" --entrypoint vllm "$image" serve /models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name DeepSeek-V4.1-Flash-1017 --tokenizer-mode deepseek_v41 \
  --host 127.0.0.1 --port 18112 --language-model-only --tensor-parallel-size 4 \
  --block-size 64 --kv-cache-dtype fp8_ds_mla \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 532480 --max-num-batched-tokens 8192 --max-num-seqs 16 \
  --no-enable-prefix-caching --enable-prompt-tokens-details \
  --no-enable-extensible-kv-cache --gpu-memory-utilization 0.9345 \
  --moe-backend aiter_triton_mxfp4_bf16 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":false}' \
  --monokernel
```

Wait for readiness before sending a separate functional request:

```bash
docker logs -f dsv41-vllm-tp4
curl --fail http://127.0.0.1:18112/health
curl --fail http://127.0.0.1:18112/v1/models
curl --fail http://127.0.0.1:18112/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25?"}],"temperature":0,"max_tokens":256,"stream":false}'
```

Stop only the container you created.

## Performance results

The image now includes the deployment defaults; its filesystem layers match
the image used previously. These results are historical measurements, and the
updated image configuration has not been independently GPU-tested.

| Test setting | Value |
| --- | --- |
| Measurement dates / runtime | 2026-12-03–04; vLLM on 4 × MI308X, TP4 |
| Workload | 20 frozen business/source tasks; 8192 requested input tokens, actual 8219–8221 |
| Output budget | 4096 tokens; EOS and stop handling enabled |
| Configurations | Mono ON and OFF; nine measured rounds per configuration and concurrency |
| Concurrency | 1, 8, 16 |
| Measured requests per configuration | C1: 180; C8: 576; C16: 1152; all 3816 requests across both configurations succeeded |
| Sampling | Streaming, temperature 0, top-p 1 |
| Prefix cache / seed | Zero cached tokens; no explicit request seed recorded |
| Warmups / request rate | Not recorded in the published results |
| Throughput timing | Output tokens over the complete closed-loop request window |
[vllm-results.csv](vllm-results.csv) contains six measured configuration
points from clean Mono ON/OFF runs.
All latencies are milliseconds; output throughput counts completion tokens
only, over the complete closed-loop request window.

| Group | Dates | Workload and coverage |
| --- | --- | --- |
| `277-clean-mono-on/off` | 2026-12-03–04 | 8K requested input; 4K output budget; C1/C8/C16; nine rounds per arm/point; 3816 successful requests |

Both arms use 20 frozen business/source tasks, temperature 0, top-p 1,
streaming, and normal EOS/stop handling (`ignore_eos=False`). Output budgets
are ceilings, not guaranteed completion lengths. Actual API prompt counts are
8219–8221. No explicit request seed was recorded.
The full-window metric includes prefill, scheduling, queuing and response
completion; the inverse of TPOT is a separate per-request quantity.

The matched clean Mono comparison changed only `--monokernel`:

| C | Mono ON | Mono OFF | ON/OFF change |
| ---: | ---: | ---: | ---: |
| 1 | 268.677 tok/s | 137.816 tok/s | +94.95% |
| 8 | 408.570 tok/s | 390.950 tok/s | +4.51% |
| 16 | 517.775 tok/s | 502.391 tok/s | +3.06% |

The gfx942 whole-layer Mono path is eligible at selected graph sizes up to
42 rows. Recorded eligible dispatch coverage was C1 100%, C8 55.07%, and
C16 5.19%. Larger buckets fall back to the ordinary path. This helps explain
why the Mono gain declines with concurrency; it does not prove that Mono
coverage alone causes high-concurrency saturation.

## Validation and limitations

- Clean A/B contained 3816 successful, nonempty responses. Cached tokens were
  zero in both arms. Successful HTTP/SSE delivery does not establish paired
  GSM8K or full business/source quality acceptance.
- Clean A/B covers an 8K requested input and a 4K output budget at C1, C8 and
  C16. The result does not establish performance outside those conditions.
- No independently measured aggregate pure-decode throughput is reported.
  Clean A/B E2E percentiles in the CSV are recomputed from the retained
  per-request E2E values, using linear percentile interpolation.
- Native ATOM uses a different container stack, BF16 KV, DSpark23 and actual
  prompt lengths 8193–8195. Cross-framework differences are confounded by these
  settings and are not a controlled ATOM-versus-vLLM comparison.
- The frozen business prompt set, raw answers, profiler traces and image
  archives remain outside this repository. Strict reruns require the same
  request set, client and full-window scoring method.

[Back to MI308X](../README.md)
