# Measurement Evidence

Store concise results and supporting metadata as Markdown, JSON, or CSV.
No measurements are included in this template.

For each run, record:

- Run identifier, date, evidence provenance, and configuration reference.
- Exact hardware, device count, topology, and software versions.
- Model revision, precision, workload scenario, and benchmark command.
- Input shapes or lengths, batch size, concurrency, warmup, and repetitions.
- Metric definitions and units, correctness outcome, and measurement variance
  where available.
- Baseline or optimized label and any differences in test conditions.

Label historical runs and current-host reproductions explicitly. Do not present
an unmeasured proposal as a validated configuration. Link large logs, profiler
traces, and other external artifacts with stable locations and checksums. The
repository's existing ignore rules exclude raw `.log` files.
