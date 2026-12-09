# Benchmark results format

Use the performance columns and ordering of the [GLM-5.2 native ATOM
results](Instinct/MI308X/glm-5.2/native-atom-results.csv), omitting non-performance
columns. New text-serving submissions use one CSV per runtime with this header:

```csv
input_length,target_output_length,concurrency,mean_ttft_ms,p99_ttft_ms,mean_tpot_ms,p99_tpot_ms,mean_itl_ms,p99_itl_ms,mean_e2e_ms,p99_e2e_ms,output_throughput_tok_s,total_throughput_tok_s
```

Input and output lengths are scenario targets in tokens; concurrency is the
maximum simultaneous requests. State actual input lengths and any material
differences from target in the deployment guide. Latencies are milliseconds;
throughputs are aggregate tokens per second.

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
