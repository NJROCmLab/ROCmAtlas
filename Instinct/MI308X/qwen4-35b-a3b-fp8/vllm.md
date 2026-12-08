# Qwen4-35B-A3B-FP8 — vLLM on one MI308X

This page records a single-MI308X Qwen4 deployment, its gfx942 adaptation,
and measured results. The runtime is vLLM, not native ATOM or the vLLM-ATOM
plugin. The 300 output-token/s single-request target was not met.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | 1 × AMD Instinct MI308X, gfx942, TP1 |
| Image | `rocmatlas/rocm_vllm:gfx942-vllm-qwen4-20261208` |
| Model | [Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8); original local FP8 checkpoint; external mount |
| Model identity | `config.json` SHA-256 `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f`; no immutable upstream revision or full weight checksum was established |
| Software | vLLM `0.35.0.dev0+g683f0b06219e`, PyTorch `2.13.0+rocm10.0.0`, HIP `7.15.26333`; host kernel `6.8.0-147-generic`, driver `7.1.3.31500000` |
| KV | `auto`, 48 GiB allocation, maximum context 1,048,576 including output, max 32 sequences |
| Speculation | MTP, one draft token |
| Decode graph | `FULL_DECODE_ONLY`, captures `[2,4,8,16,32,64]`, compilation mode 0 |
| Expert backend | gfx942 AITER FP8 block-scale experts and routing; `--moe-backend aiter` |
| Hyperconnection | gfx942 AITER two-stage combine-and-mix for eligible small shapes |
| Other | Engram CPU offload as resolved in the runtime, prefix caching enabled, GDN Triton kernel |

The image includes the gfx942 runtime adaptations but not model weights. Its
patched MoE dispatch is enabled while the global AITER switch is off; do not
assume this behavior for another image. Its Docker image ID is `sha256:f9f043fc209fab6fbad6c5d12f084b02901d484907cfb3492c8033249ff2672c`
and registry manifest digest is
`sha256:605de2e207ec888dbcdf5cc1a89fd0bd92346dcb2c24d0092b50f2d03e0c428c`.
The packaged image passed a short functional check and one 1M retrieval check.
The throughput matrix was measured on its predecessor with equivalent runtime
files mounted; the full matrix was not rerun on the packaged image.

## Pull the deployment image

```bash
docker pull rocmatlas/rocm_vllm:gfx942-vllm-qwen4-20261208
```

## Start the service

Mount the directory containing `Qwen4-35B-A3B-FP8` as `/models`. On the
measured host GPU0 was selected with `HIP_VISIBLE_DEVICES=0` and device group
IDs were 44 and 993; use the actual device IDs and group permissions on the
target host.

```bash
model_root=/path/to/models
image=rocmatlas/rocm_vllm:gfx942-vllm-qwen4-20261208

docker run -d --name qwen4-mi308x \
  --network host --shm-size 8g \
  --device /dev/kfd --device /dev/dri \
  --group-add 44 --group-add 993 \
  -e HIP_VISIBLE_DEVICES=0 \
  -v "$model_root:/models:ro" \
  --entrypoint vllm "$image" serve /models/Qwen4-35B-A3B-FP8 \
  --trust-remote-code --served-model-name Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 18130 --tensor-parallel-size 1 \
  --max-model-len 1048576 --max-num-seqs 32 --gpu-memory-utilization 0.85 \
  --kv-cache-dtype auto --kv-cache-memory-bytes 48G \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,32,64]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --moe-backend aiter

curl --fail http://127.0.0.1:18130/health
curl --fail http://127.0.0.1:18130/v1/models
```

The launch command reproduces the image's default serving arguments. The model
is served on `127.0.0.1:18130`; the mounted model and compatible GPU/driver are
required. Stop only your own container with `docker stop qwen4-mi308x`.

## Performance results

[vllm-results.csv](vllm-results.csv) is the single performance table. 
The local ShareGPT selection supplies the inputs. The benchmark was run with `num_warmups=0` and `ready_check_timeout_sec=0`:
there were no dedicated warmup requests or initial ready-check request. The
long-lived service had prior activity and cache state, so this does not mean
the measured requests began on a cold service. For C1/C4/C8/C16/C32, the
number of measured requests per round was 8/8/16/32/32 at 1K, 5/8/8/16/32
at 8K, and 1/4/8/16/32 at both 32K and 128K. At 1M it was one request at
C1 and four at C4. Therefore request counts are not consistently a fixed
multiple of concurrency, and many high-concurrency rounds have only one
request per concurrent slot.
The benchmark uses the OpenAI chat backend, streaming, temperature 0, thinking
disabled, and a 1024-token output budget; the 1M retrieval uses a 256-token
budget. EOS is honored, so actual outputs can be shorter. Output throughput
is the benchmark's aggregate output throughput, including input processing and
client-side timing, not per-request decode speed. Total throughput also counts
input tokens reported for requests, including cache hits; it does not measure
the number of tokens physically recomputed. The benchmark reports ITL
between streamed chunks; speculative decoding can emit multiple tokens per
chunk, so ITL should not be interpreted as one interval per generated token.

Prefix caching is enabled. The 8K dataset contains five distinct prompts;
32K and 128K each contain one. These prompts are repeated where concurrency
requires more inputs, which produces a cache-friendly workload. Cache state
is not reset between non-1M rounds: the first run can include a cold prefill
and later runs can reuse its prefix. Each 1M round
uses a distinct cache salt and tests the same 1,048,305-token retrieval input;
concurrent requests in a round share that salt and identical input. At C4,
monitoring observed one active request and three waiting for capacity while
the shared prefix was processed; client concurrency does not imply four
independent 1M contexts simultaneously resident in KV cache.
The context limit includes output: with a 1024-token output budget, at most
1,047,552 input tokens fit.

Input length is the scenario target (1000, 8000, 32000 or 128000); the
selected real inputs were respectively 951–1042, 7606–8254, 31266 and
127912 tokens. The 1M input length is exact.

The benchmark results retain the tool's native TTFT, TPOT, ITL and E2E
statistics. The exporter only reads the saved tool JSON and averages the
three values for each metric. Dataset texts and individual responses remain
local and are not included in this repository.

## Quality and limitations

- All three 1M C1 responses and all twelve C4 responses retrieved the three
  expected descriptions.
  The C1 outputs contained 22, 27 and 22 tokens; this is a retrieval test with
  a 256-token budget, not a 1M/1K output benchmark.
- GSM8K C16: 1278/1319 correct with numeric fallback, 1270/1319 with an
  explicit `####` answer; C32 first 64: 63/64. These are short-input tests.
- The 128K summarization input is approximately 1,876 physical data lines;
  outputs often state approximately 700+ company records. This count is
  inaccurate and physical lines have not been verified as formal CSV rows.
- In the official streaming matrix, a 1K C8 response contained a run of
  3,920 repeated full-block characters. Its benchmark throughput is retained;
  this response is not evidence of useful-content generation.
- Two responses in the earlier short-input matrix repeated HTML space entities;
  one ended at the output cap. Selected token-cycle checks of the later long
  runs found no flags, which does not exclude semantic repetition.
- 8K/32K/128K samples are small; many responses hit the output budget.
  Requests succeeding does not establish accuracy on arbitrary documents.
- Dataset texts, answers, model weights and source per-request JSON are not
  included in this repository.

[Back to MI308X](../README.md)
