# Benchmark results format

Use the hardware model to identify the platform. Keep machine identifiers
and local paths out of result filenames, headers and values.

For new text-serving submissions, use one CSV per runtime with the following
header and column order. Older result files may contain additional columns.

```csv
input_length,target_output_length,concurrency,output_throughput_tok_s,total_throughput_tok_s,mean_ttft_ms,p99_ttft_ms,mean_tpot_ms,p99_tpot_ms,mean_itl_ms,p99_itl_ms,mean_e2e_ms,p99_e2e_ms
```

Input and output lengths are scenario targets in tokens; concurrency is the
maximum simultaneous requests. State actual input lengths and any material
differences from target in the deployment guide. Latencies are milliseconds;
throughputs are aggregate tokens per second.
Format throughput and latency measurements to two decimal places; keep token
lengths, concurrency and configuration counts as integers. When multiple
configurations or datasets share a CSV, put distinguishing fields such as
`tensor_parallel_size`, `instances` or `dataset` before the standard columns.
Keep separately measured additional metrics after the standard columns.

Each row represents one input length, output budget and concurrency. If three
rounds were run, report the arithmetic mean of each metric returned by the
benchmark. A reported p99 is then the mean of the three tool-reported p99s,
not a pooled p99. Do not estimate missing metrics; leave them blank and explain
which measurements were unavailable. Keep the original per-round results and
logs in local or authorized artifact storage.

For video or other non-text workloads, use a workload-specific result schema
with appropriate settings, metrics and units.

Only map tool field names to the standard names; do not replace native tool
metrics with separately calculated numbers. For example, vLLM's `mean_e2el_ms`,
`p99_e2el_ms`, `output_throughput` and `total_token_throughput` map to the
corresponding E2E and throughput columns. Document the benchmark version,
dataset, sample count, cache behavior, metric definitions, failures, accuracy
and repetition checks in the deployment guide. ITL may describe intervals
between streamed chunks rather than individual output tokens.

Keep unrelated metadata, success counts, dataset hashes, file paths, cache
policy and output stop reasons out of the performance table. Publish only
supported, completed results. Keep evidence for failed or incomplete candidates
separately; describe observed limitations that affect the published result.
