# Qwen4-35B-A3B-FP8 — vLLM on MI308X

**Configuration:** FP8 weights · KV cache auto · TP1 · MTP1

This page records a single-MI308X Qwen4 deployment, its gfx942 adaptation,
and measured results using vLLM.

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
| Other | Engram CPU offload as resolved in the runtime, prefix caching enabled by default; disabled during the benchmarks below; GDN Triton kernel |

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
  --network host --shm-size 8g --device /dev/kfd --device /dev/dri \
  --group-add 44 --group-add 993 -e HIP_VISIBLE_DEVICES=0 \
  -v "$model_root:/models:ro" --entrypoint vllm "$image" serve /models/Qwen4-35B-A3B-FP8 \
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

The image supplies the fixed runtime environment; serving arguments are shown above. The model
is served on `127.0.0.1:18130`; the mounted model and compatible GPU/driver are
required. Stop only your own container with `docker stop qwen4-mi308x`.

## Performance results

| Test setting | Value |
| --- | --- |
| Runtime / benchmark | vLLM on 1 × MI308X, TP1; `vllm bench serve`, OpenAI chat backend |
| Dataset | Local real ShareGPT selection; 8K has five unique prompts, 32K and 128K one each, repeated as needed |
| Input lengths | Targets 1000, 8000, 32000, 128000; 1M retrieval uses 1048305 actual tokens |
| Output budget | 1024 tokens; 1M retrieval uses 256; EOS is honored |
| Concurrency | C1, C4, C8, C16, C32 for 1K–128K; C1, C4 and C8 for 1M |
| Rounds / measured requests | Three rounds per point; `4 × concurrency` measured requests per round |
| Warmups | One unmeasured request per round |
| Sampling | Streaming, temperature 0, thinking disabled |
| Prefix cache | Disabled for these measurements; observed query and hit counters were zero |
| Request rate / seed | Not recorded in the published results |
| Reported values | Arithmetic mean of three benchmark results; P99 is the mean of per-run P99 values |
[vllm-results.csv](vllm-results.csv) is the single performance table. The 1K,
8K, 32K and 128K scenarios have completed three rounds at C1, C4, C8, C16 and
C32. The 1M C1, C4 and C8 scenarios are complete. Every reported performance value is the
arithmetic mean of the corresponding values returned by three `vllm bench serve` runs. P99 is the mean of the per-run p99
values, not a percentile recalculated from pooled requests. Latencies are in
milliseconds and throughputs are aggregate tokens per second.

The benchmark service used the same model, image predecessor and overlays as
above, with `--no-enable-prefix-caching`. Its startup log recorded
`enable_prefix_caching=False`; observed prefix-cache query and hit counters
were zero. Each round included one unmeasured warmup request followed by
`4 × concurrency` measured requests. The local real ShareGPT selection is used
without random inputs; for 8K there are five unique prompts and for 32K/128K
one prompt each, repeated to reach the request count. The 1M retrieval
uses the same real input for each request. Inputs are processed
without prefix-cache reuse. Temperature is 0, thinking is disabled, streaming
is enabled, and EOS is honored. The output budget is 1024 tokens, or 256 for
1M, and actual output may be shorter.

The 128K C32 run encountered scheduling delays and observed preemptions;
reported timings include waiting and recomputation. During 1M C8, a
monitoring snapshot showed two requests running and six waiting. The 1M C8
latencies therefore include substantial queueing. Total throughput counts
input and output tokens. The benchmark reports ITL between streamed chunks;
speculative decoding can emit multiple tokens in a chunk, so ITL is not
necessarily one interval per output token.

Input length is the scenario target (1000, 8000, 32000 or 128000); the
selected real inputs were respectively 951–1042, 7606–8254, 31266 and
127912 tokens. The 1M retrieval input has exactly 1,048,305 tokens. The model
context limit includes output: reserving 1024 output tokens leaves at most
1,047,552 input tokens.

The local exporter reads native benchmark JSON and averages the three returned
values for each metric. Dataset texts and individual responses remain local.

## Quality and limitations

- All 156 1M C1/C4/C8 retrieval responses matched the three expected descriptions.
  The 1M scenario uses a 256-token output budget.
- A literal repetition scan of all 3,084 measured responses found no empty
  responses or contiguous repeated patterns of at least 200 characters.
  This bounded mechanical check does not rule out semantic repetition.

- 8K/32K/128K samples are small; many responses hit the output budget.
  Requests succeeding does not establish accuracy on arbitrary documents.
- Dataset texts, answers, model weights and source per-request JSON are not
  included in this repository.

[Back to MI308X](../README.md)
