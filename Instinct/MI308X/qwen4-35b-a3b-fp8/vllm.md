# Qwen4-35B-A3B-FP8 — vLLM on one MI308X

This page records a single-MI308X Qwen4 deployment, its gfx942 adaptation,
and measured results. The runtime is vLLM, not native ATOM or the vLLM-ATOM
plugin. The 300 output-token/s single-request target was not met.

## Environment and image

| Item | Recorded configuration |
| --- | --- |
| Hardware | 1 × AMD Instinct MI308X, gfx942, TP1 |
| Image | `cubeforge/rocm_vllm:gfx942-vllm-qwen4-20261208` |
| Model | ModelScope `Qwen/Qwen4-35B-A3B-FP8`; original local FP8 checkpoint; external mount |
| Model identity | `config.json` SHA-256 `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f`; no immutable upstream revision or full weight checksum was established |
| Software | vLLM `0.35.0.dev0+g683f0b06219e`, PyTorch `2.13.0+rocm10.0.0`, HIP `7.15.26333`; host kernel `6.8.0-147-generic`, driver `7.1.3.31500000` |
| KV | `auto`, 48 GiB allocation, maximum context 1,048,576 including output, max 32 sequences |
| Speculation | MTP, one draft token |
| Decode graph | `FULL_DECODE_ONLY`, captures `[2,4,8,16,32,64]`, compilation mode 0 |
| Expert backend | gfx942 AITER FP8 block-scale experts and routing; `--moe-backend aiter` |
| Hyperconnection | gfx942 AITER two-stage combine-and-mix for eligible small shapes |
| Other | Engram CPU offload as resolved in the runtime, prefix caching enabled, GDN Triton kernel |

The image contains the runtime changes that were previously mounted into the
measured service, including gfx942 compiled extensions and Python overrides.
The [overlay manifest](overlay-manifest.json) records their content hashes and
image paths. The image does **not** contain model weights or benchmark data.
The evaluated predecessor was local image ID
`sha256:c418d27ccabd9af268b5313bfe5a3dd4ccedb58d630dcac964566e21b57b7876`
plus those overlays. The independent packaged-image validation is recorded
below. The global AITER switch is deliberately off while a version-specific
patched dispatch enables the selected MoE path and router; do not generalize
this combination to a different vLLM/AITER build.

The packaged image has Docker image ID
`sha256:f9f043fc209fab6fbad6c5d12f084b02901d484907cfb3492c8033249ff2672c`.
The prepared OCI manifest digest is
`sha256:605de2e207ec888dbcdf5cc1a89fd0bd92346dcb2c24d0092b50f2d03e0c428c`.
Its ten embedded overlay files matched the previously mounted files by SHA-256.
An independent startup on GPU0 passed four GSM8K smoke questions and the same
1,048,305-token retrieval input (three of three answers, 129.95 seconds,
22 completion tokens, natural EOS). The full throughput matrix below was
measured on the predecessor image with the equivalent files mounted; it was
not independently rerun on the packaged image.

## Launch

Mount the directory containing `Qwen4-35B-A3B-FP8` as `/models`. On the
measured host GPU0 was selected with `HIP_VISIBLE_DEVICES=0` and device group
IDs were 44 and 993; use the actual device IDs and group permissions on the
target host.

```bash
docker pull cubeforge/rocm_vllm:gfx942-vllm-qwen4-20261208
model_root=/path/to/models
image=cubeforge/rocm_vllm:gfx942-vllm-qwen4-20261208

docker run -d --name qwen4-mi308x \
  --network host --shm-size 8g \
  --device /dev/kfd --device /dev/dri \
  --group-add 44 --group-add 993 \
  -e HIP_VISIBLE_DEVICES=0 \
  -v "$model_root:/models:ro" "$image"

curl --fail http://127.0.0.1:18130/health
curl --fail http://127.0.0.1:18130/v1/models
```

The image default command uses the configuration in the table and serves
`Qwen4-35B-A3B-FP8` on `127.0.0.1:18130`; the model mount and matching host
GPU/driver are required. Host resource availability and AMD runtime support
must be checked independently. This image must not be treated as a general
MI355X/MXFP4 implementation.

## Results and benchmark contract

- [vllm-results.csv](vllm-results.csv): 108 measured rounds, 1,506 requests,
  no HTTP/request errors, covering C1/4/8/16/32 for approximately 1K, 8K,
  32K and 128K inputs. Rows are individual rounds, not pooled samples.
- [vllm-1m-results.csv](vllm-1m-results.csv): three single-request, cold-cache
  tests with 1,048,305 actual prompt tokens and a 256-token output budget.
- [export-results.py](scripts/export-results.py): regenerates aggregate CSVs
  from retained per-request JSON if those external artifacts are available.

The dataset is the locally retained real ShareGPT selection; no random
inputs or forced EOS are used. Each non-streaming request uses temperature 0,
thinking disabled and maximum output 1024; actual outputs may end sooner.
Output throughput = actual generated tokens / wall time for the complete
request batch, including input processing, queuing and client overhead. C>1
is aggregate throughput, not per-request decode speed. Non-streaming runs do
not measure TTFT or TPOT; corresponding CSV cells are empty, not zero.
The 1M streaming runs measure first visible content time from HTTP submission.

| Approximate input / output budget | C1 | C4 | C8 | C16 | C32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1K / 1K, isolated cache | 226.85 | 561.29 | 931.98 | 1402.80 | 1914.58 |
| 8K / 1K, isolated cache | 197.37 | 386.46 | 589.24 | 715.52 | 831.88 |
| 32K / 1K, isolated cache | 148.32 | 252.00 | 310.88 | 345.22 | 364.96 |
| 128K / 1K, isolated cache | 70.36 | 86.81 | 89.05 | 81.48 | 82.36 |
| 32K / 1K, cache reuse allowed | 213.88 | 577.07 | 1009.77 | 1504.97 | 2281.52 |
| 128K / 1K, cache reuse allowed | 217.71 | 565.09 | 909.38 | 1571.11 | 2106.39 |

Units are aggregate output tok/s. Three-round points show the median;
32K isolated C16/C32 and 128K isolated C4/C8/C16/C32 have one measured round.
Actual inputs were 951–1042, 7606–8254, 31266, and 127912 tokens,
respectively. The 8K set contains only five unique prompts, and the 32K/128K
sets one each. Concurrent reuse of the same prompt is a cache-friendly case,
not a workload of independent documents. Isolated-cache tests apply a distinct
`cache_salt` to each request without changing the prompt. The 128K C32 isolated
batch took 384.48 seconds, with scheduler preemption observed.

1M C1 had first-visible-content times 127.640/127.549/127.561 seconds;
all three requests retrieved the three expected entries correctly, ended by
EOS, and generated only 27/22/27 tokens. This is not an observation of 1K
output at a 1M prompt length. Reserving 1024 output tokens under this model
limit leaves at most 1,047,552 tokens of input.

## Quality and limitations

- GSM8K C16: 1278/1319 correct with numeric fallback, 1270/1319 with an
  explicit `####` answer; C32 first 64: 63/64. These are short-input tests.
- The 128K summarization input is approximately 1,876 physical data lines;
  outputs often state approximately 700+ company records. This count is
  inaccurate and physical lines have not been verified as formal CSV rows.
- Two responses in the earlier short-input matrix repeated HTML space entities;
  one ended at the output cap. Selected token-cycle checks of the later long
  runs found no flags, which does not exclude semantic repetition.
- 8K/32K/128K samples are small; many responses hit the output budget.
  Requests succeeding does not establish accuracy on arbitrary documents.
- These are measured gfx942 results, not MI355X data. Dataset texts, answers,
  model weights and source per-request JSON are not included in this repository.

[Back to MI308X](../README.md)
