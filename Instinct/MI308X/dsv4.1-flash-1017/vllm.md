# DeepSeek-V4.1-Flash-1017 — vLLM measurements on MI308X

This page records a four-MI308X vLLM deployment and its measured performance.
It is a separate runtime from [native ATOM](native-atom.md), not a
vLLM-with-ATOM-plugin result.

## Environment

| Item | Recorded configuration |
| --- | --- |
| Hardware | 4 × AMD Instinct MI308X, gfx942, TP4 |
| vLLM distribution | `0.34.0+rocm100`; imported module reports `0.34.0` |
| Container | Local image `local/dsv41-vllm-mi308x-tp4:277-20261202`; Docker ID `sha256:fa8f8b5ef9f07ebc39603cf27db34f45e3d9b9901910a122f2ca9e2fb2f3e21a` |
| Container stack | PyTorch `2.13.0+rocm10.0.0`; `torch.version.hip=7.15.26333` |
| Recorded host kernel | Linux `6.8.0-147-generic`, x86_64; host distribution/driver not fully recorded in the exported result table |
| Model | Original DeepSeek-V4.1-Flash-1017 checkpoint, FP4 expert / FP8 weight storage |
| MoE | `aiter_triton_mxfp4_bf16` |
| Cache | `fp8_ds_mla` KV and FP8 indexer KV |
| Speculation | DSpark5, greedy draft, block rejection, adaptive verification disabled |
| Scheduling | Maximum model length 532480, batch-token limit 8192, maximum sequences 16 |
| Graph | `FULL_DECODE_ONLY`, request capture sizes `[1,2,4,8,16]` |
| Other | Prefix/extensible KV caching disabled; Engram CPU offload; `VLLM_MOE_SKIP_PADDING=1`; Mono enabled unless explicitly marked OFF |

No Docker Hub image for this vLLM runtime is published by this guide. Its
publication is pending; the ATOM Docker Hub tag must not be substituted for it.
Retain the exact local image and bundled dependencies to reproduce these rows.
These container versions do not establish that the host driver was upgraded.
No immutable upstream model revision or full weight-content checksum is
established by these measurements; do not assume a different checkpoint with
the same serving name is equivalent.

## Recorded launch method

With the recorded image already available locally, reserve four idle GPUs,
set `model_dir`, and use the device indices assigned on that machine:

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
image=local/dsv41-vllm-mi308x-tp4:277-20261202

docker run -d --name dsv41-vllm-tp4 \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MOE_SKIP_PADDING=1 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" \
  --entrypoint /usr/bin/env "$image" -u HIP_VISIBLE_DEVICES \
  vllm serve /models/DeepSeek-V4.1-Flash-1017 \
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

Stop only the container you created. No new service was launched while writing
this guide.

## Performance results

[vllm-results.csv](vllm-results.csv) contains 12 measured configuration points.
All latencies are milliseconds; output throughput counts completion tokens
only, over the complete closed-loop request window.

| Group | Dates | Workload and coverage |
| --- | --- | --- |
| `277-mono-on-retest` | 2026-12-03 | 8K requested input; 1K/4K output budgets; C1/C8/C16; three rounds per point; 1272 successful requests |
| `277-clean-mono-on/off` | 2026-12-03–04 | 8K requested input; 4K output budget; C1/C8/C16; nine rounds per arm/point; 3816 successful requests |

Both groups use 20 frozen business/source tasks, temperature 0, top-p 1,
streaming, and normal EOS/stop handling (`ignore_eos=False`). Output budgets
are ceilings, not guaranteed completion lengths. Actual API prompt counts are
8219–8221. In the retest, one concurrency-sized warmup batch (1, 8 or 16
requests) precedes the first round of each point and is excluded. No explicit
request seed was recorded.
The full-window metric includes prefill, scheduling, queuing and response
completion; the inverse of TPOT is a separate per-request quantity.

The three-round retest produced:

| C | Output budget | Output throughput | P50 TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 1024 | 233.069 tok/s | 672.911 ms |
| 8 | 1024 | 336.196 tok/s | 815.134 ms |
| 16 | 1024 | 408.952 tok/s | 978.965 ms |
| 1 | 4096 | 270.727 tok/s | 674.934 ms |
| 8 | 4096 | 416.846 tok/s | 816.533 ms |
| 16 | 4096 | 513.324 tok/s | 981.712 ms |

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

- The 1272-request retest retained per-request SSE records, 18 round reports,
  36 metrics snapshots and resource samples. Separate pre/post functional
  requests were recorded. These checks do not establish paired GSM8K or full
  business/source quality acceptance.
- Clean A/B contained 3816 successful, nonempty responses. Cached tokens were
  zero in both arms. Successful HTTP/SSE delivery is distinct from answer quality.
- The retest has no 2K point. Its C1 1K throughput and TTFT miss the delivery
  thresholds in the native-ATOM guide. Neither C16 aggregate throughput nor
  a single-request inverse-TPOT speed is a C1 acceptance score.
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
