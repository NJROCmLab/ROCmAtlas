# GLM-5.2-FP8: Native ATOM, MI308X TP8

**Status: Historically validated for the explicitly recorded workloads.**
This is a deployment and evidence archive from node3. The 2026-11-12 ingestion
verified files, hashes, result consistency, and current device/image metadata;
it did not launch or retest the model.

## Start here

- [Deployment and environment](deployment.md): image identities, launch command,
  readiness, validation, and limits on rebuilding from source.
- [Complete results and campaign coverage](results/README.md): all recoverable
  campaigns, performance tables, failures, and provenance caveats.
- [All benchmark records](results/all-benchmark-records.csv): available metrics
  from individual benchmark artifacts, including failed and incomplete records.
- [Source manifest](results/source-manifest.json): original paths, archived paths,
  byte counts, and SHA256 hashes for every copied source file.
- [Troubleshooting and limitations](troubleshooting.md).

## Recorded native configuration

| Setting | Value |
| --- | --- |
| Hardware | 8 x AMD Instinct MI308X; TP8; gfx942 |
| Model | Local GLM-5.2-FP8, `glm_moe_dsa`, MTP shared head |
| Weight / runtime quantization | FP8 checkpoint; `ptpc_fp8` online quantization with exclusions |
| KV / index cache | FP8 / FP8 in recorded engine arguments |
| Speculation | MTP, 3 speculative tokens |
| Block size / maximum sequences | 16 / 512 |
| GPU memory utilization | 0.83 |
| Prefix caching | Disabled |
| Graph capture sizes | 1, 2, 4, 8, 16, 32, 64 |
| Model context setting | No explicit CLI limit in baseline; resolves to 1,048,576 from config |
| Recorded capacity | Approximately 44,400–45,138 blocks per rank in the examined long-context startup; not a guaranteed 1M input capacity |

Do not interpret `AITER_QUICK_REDUCE_QUANTIZATION=INT4` as INT4 model weights.
It configures a communication path; checkpoint, activation, KV, and collective
precision must be recorded separately.

## Representative outcomes

| Contract / campaign | Outcome |
| --- | --- |
| August 29: decimal 1000 input, target 1024 output, C256 | 256/256 requests; 2721.29 output tok/s |
| September 8: 8192 input, target 1024 output, C64 | 80/80; 677.49 output tok/s; mean TTFT 27.19 s |
| Final unified-image validation: 8192/1024, C8, 40 requests, 1 warmup | 429.23 and 452.62 output tok/s; 40/40 each |
| Native baseline: 524,288 input, 8 output, C1 | 1/1; mean TTFT 245,382.30 ms |
| Native baseline: 1,048,576 input, 8 output, C1 | 0/1; no valid latency measurement |

The August high-concurrency scan and September smaller-request scans are
different contracts. The final-image two-run mean is 440.925 output tok/s;
it demonstrates preserved operation under that contract, not a statistically
established speedup or full production capacity.

## Layout

```text
native-atom-fp8-tp8/
├── README.md
├── deployment.md
├── troubleshooting.md
├── configs/inspection-2026-11-12/
├── scripts/
│   ├── summarize_results.py
│   └── historical/
├── docker/historical-unified/
└── results/
    ├── README.md
    ├── all-benchmark-records.csv
    ├── source-manifest.json
    └── raw/
```

Original scripts and logs remain unchanged, including their original language.
The English guides explain their status and caveats. Archived scripts can start
or stop services; they are evidence, not commands to execute during inspection.

[Back to GLM-5.2](../README.md)
