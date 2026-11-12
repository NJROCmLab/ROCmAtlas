# Instinct Deployment Recipe Template

Copy this directory to `Instinct/<hardware>/<model>/<recipe>/` and replace
this introduction and all placeholders with actual content. The initial status
is **Draft**. Keep the sections relevant to your procedure and remove unused
artifact directories.

## Overview

Describe the workload, intended outcome, and optimization or deployment method.
State the scope and known limits of the recipe.

## Validation status

| Field | Value |
| --- | --- |
| Status | Draft / Historically validated / Reproduced |
| Evidence provenance | Historical run / Current-host reproduction / Unmeasured proposal |
| Measurement date | YYYY-MM-DD, or Not measured |
| Last verified | YYYY-MM-DD, or Not verified |
| Source | Original experiment, source commit, or historical record location |

Use `Reproduced` only after executing the documented procedure on the recorded
system. Label imported historical results separately from new measurements.

## Hardware and software

| Component | Exact configuration |
| --- | --- |
| Product line / hardware SKU | Fill in |
| Execution device / GPU architecture | Fill in |
| Device count / memory per device | Fill in |
| Host CPU / system RAM | Fill in |
| Topology / interconnect | Fill in, or Not applicable |
| Firmware / UMA / GTT settings | Fill in, or Not applicable |
| Operating system / kernel | Fill in |
| GPU driver / ROCm | Fill in |
| Framework / version / source commit | Fill in |
| Container image / digest | Fill in, or Not applicable |
| Additional dependencies / patches | Fill in, or Not applicable |

## Model and workload

| Component | Exact configuration |
| --- | --- |
| Model identifier / source | Fill in |
| Model revision / weight format | Fill in |
| Weight / activation / KV-cache precision | Fill in, or Not applicable |
| Quantization method / calibration data | Fill in, or Not applicable |
| Scenario | Serving, offline inference, training, diffusion, or other |
| Parallelism / batch size / concurrency | Fill in |
| Input / output shapes or lengths | Fill in |
| Dataset / request distribution / seed | Fill in |

## Preparation

Document model acquisition, storage requirements, permissions, dependencies,
patches, and build steps. Pin versions and revisions. State the working directory
for commands and explain required environment variables and device selection.
List the scripts, configurations, or container files used by these steps.

## Deployment

Provide the exact build and launch commands. Explain configuration values and
how to confirm the process or service is ready. Include a minimal inference
request or workload invocation and the expected behavior.

## Correctness validation

Record the reference implementation or expected outputs, validation inputs,
comparison metric, tolerances, command, and observed outcome. For serving, include
a functional request and response check before benchmarking.

## Optimization

Describe the baseline configuration, each material change, and its rationale.
Record relevant environment variables, kernel or framework flags, parallelism,
memory settings, and final configuration. Include regressions or rejected changes
when they help explain the chosen method.

## Benchmark and results

Provide the exact benchmark command, warmup, duration or request count,
repetitions, input distribution, concurrency, and measurement tools. Identify the
meaning and units of every metric, including latency percentiles and throughput
definitions where applicable. Link the evidence in `results/`.

| Metric / unit | Baseline | Optimized | Conditions / evidence |
| --- | --- | --- | --- |
| Replace with an actual metric | Not measured | Not measured | Fill in |

Compare matching conditions or explain the differences. Do not infer a speedup
without measured baseline and optimized results. Separate historical evidence
from current-host reproduction and include correctness outcomes for both runs.

## Troubleshooting and limitations

Record observed symptoms, causes, verified fixes, unsupported configurations,
and remaining issues. Explain cleanup and shutdown steps when applicable.

## Artifacts

- `scripts/`: preparation, launch, validation, and benchmark scripts.
- `configs/`: exact baseline and optimized configuration files.
- `docker/`: Dockerfiles, build instructions, and image references.
- `results/`: concise evidence, measurement metadata, and large-artifact references.

## References

Link relevant upstream documentation, source commits, model cards, and original
experiment records. Identify which sources describe historical environments.
