# <Model> — <Engine> on <Hardware>

**Configuration:** <precision> · <parallelism> · <speculative decoding, if enabled>

Copy this file to `Ryzen/<hardware>/<model>/<method>.md`. Keep the
associated `<method>-results.csv` beside it. Replace the placeholders with
facts for the published method.

## Environment and configuration

Identify hardware by model only. Omit hostnames, internal node labels, private
IP addresses, local usernames, serial numbers and machine-specific paths.

| Item | Recorded configuration |
| --- | --- |
| Hardware | Exact Ryzen processor, execution device, RAM and UMA/GTT settings |
| Software | OS/kernel, driver, ROCm, framework and relevant versions |
| Docker Hub image | `docker.io/rocmatlas/<repository>:<tag>`; record image ID and manifest digest separately |
| Model | [<ModelScope model ID>](https://modelscope.cn/models/<namespace>/<model-id>); revision and weight format where established |
| Precision | Weight, compute and cache precision |
| Runtime | Device count, parallelism, context, cache and relevant serving settings |

Verify the ModelScope link points to the actual model and precision. State when
an immutable revision or full weight identity is unavailable. State whether
model weights are included and describe any required mounts.

## Pull the deployment image

```bash
docker pull docker.io/rocmatlas/<repository>:<tag>
```

Use the same published, ready-to-run image in the launch command. Deployment
requires no image build or installation of runtime packages or source patches.
Replace the placeholder with the actual image address.

## Start the service

Set host-specific model paths, device selection, permissions and ports for the
machine. Show the complete service command and key model, precision,
parallelism and scheduling arguments. Keep fixed runtime environment variables
in the image when appropriate; do not hide the service command or key arguments.

```bash
# Replace placeholders with the actual Docker and service command.
docker run <device-and-mount-options> <image> <server-command-and-arguments>
```

Match the image's entrypoint: specify `--entrypoint` when needed to run the
shown service command. Add readiness, functional-check and shutdown commands
that apply to the deployed service.

## Performance results

[<method>-results.csv](<method>-results.csv) contains the published results.

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | Date, exact hardware and runtime |
| Dataset / workload | Dataset or workload and input selection |
| Input / output | Input lengths and output budgets or media shapes |
| Concurrency / parallelism | Tested concurrency, GPU count and TP/SP/other layout |
| Requests / rounds | Measured requests and repetitions per point |
| Warmups | Warmup count per point |
| Sampling / cache | Relevant sampling, stop behavior and cache policy |
| Metrics / units | Metric definitions, timing window and units |

Replace or extend rows for the actual workload. For video generation, include
resolution, frame count, frame rate, denoising steps and GPU configuration.
Mark unrecorded values as such; do not infer measurements. Explain the scope,
aggregation and validation of the published results. For text-serving results,
follow [Benchmark results format](https://github.com/NJROCmLab/ROCmAtlas/blob/main/BENCHMARK_RESULTS_FORMAT.md); keep
media-generation metrics appropriate to the workload.

For text serving, format throughput and latency measurements to two decimal
places and use integer values for token lengths, concurrency and configuration
counts. Put distinguishing configuration or dataset columns before the
standard columns when needed. Use the following CSV header.

```csv
input_length,target_output_length,concurrency,output_throughput_tok_s,total_throughput_tok_s,mean_ttft_ms,p99_ttft_ms,mean_tpot_ms,p99_tpot_ms,mean_itl_ms,p99_itl_ms,mean_e2e_ms,p99_e2e_ms
```

## Limitations and troubleshooting

Describe conditions and known limitations that affect this published method,
its results and reproduction. Keep raw evidence outside the repository.
