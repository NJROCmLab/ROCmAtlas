# Qwen3.8-Flash-Next — Gufo on three Ryzen AI Max+ 495 systems

**Windows performance case study · UD-Q4_K_XL · three integrated GPUs · six USB4 links · Q8_0 MTP with up to seven drafts**

Moving complete state-space model (SSM) head groups off the slower GPU saved
**14.65 ms and 14.05 ms** of prefill time in two independent comparisons.
All 12 paired prefill measurements improved. The highest quality-checked rate,
**4,187.78 tok/s**, came from an earlier system state. The last configuration
reached **4,141.81 tok/s prefill and 124.44 tok/s decode**.

The measurements come from a custom Windows port based on
[Gufo at a999e63](https://github.com/gufo-org/gufo/tree/a999e639b4c570d5e89399a1908f23ca6a54f1ed).
The three-host runtime and private prompts are unavailable for download.
[Upstream Gufo documents two-host execution](https://github.com/gufo-org/gufo/blob/d7c1158e57d9b62bd2fcaaaf4be3b81290af6a0f/docs/two-machines/README.md).
This note describes how to diagnose work imbalance on an existing port.

## Test conditions

| Test setting | Value |
| --- | --- |
| Measurement dates | December 22–25, 2026, UTC+8 |
| Hardware | Three Ryzen AI Max+ 495 systems, each with a Radeon 8065S iGPU (gfx1151) and 192 GiB of shared physical memory |
| Memory after the power cycle | 128 GiB reserved for graphics per system. The HIP-reported addressable window overlaps system memory. Earlier reservation sizes were not verified per run. |
| Software | Windows build 29728 and graphics driver 32.0.32031.5009 in the December 24 inventory. The port used the ROCm 10.2 runtime path and compatibility libraries. Some HIP objects used the ROCm 7.2 toolchain. |
| Weights | Four [UD-Q4_K_XL GGUF shards](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q4_K_XL) and the [Q8_0 MTP sidecar](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/f5d175de2cf7f720d45d6064019a81fcf056e986/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf). All five file digests match this revision. |
| Compute | Main expert matrix kernels use FP16 operands and FP32 accumulation. The port uses a mix of quantized and floating-point transfers. Cache precision was not independently verified. |
| Interconnect | Windows NetworkDirect over USB4. Each pair of systems used one 80 Gb/s and one 40 Gb/s link. These are link classes. Application bandwidth was not inferred from them. |
| Workload | One request at a time across all three GPUs. Fresh 4,096-token session, 1,024 new input tokens and 1,024 generated tokens. No prefix reuse or early stop in the timed workload. |
| Sampling | Temperature 0, seed 42, MTP draft limit 7 |
| Repetitions | One separate warmup and three distinct measured prompts per configuration, identical inputs across comparisons. All measured requests retained. |

## Results

The [CSV](qwen3.8-flash-next-gufo-usb4-results.csv) contains arithmetic means
and medians for each configuration. The table shows **medians**. For each
request, take the largest duration reported by any rank for each phase and
for the full engine request separately. Phase rate is 1,024 divided by that
phase's duration in seconds. The request timer spans input synchronization
through the final GPU synchronization. It includes work between phases.
Adding phase medians would mix requests and ranks.

| Configuration | Date | Prefill tok/s | Decode tok/s | Prefill ms | Engine request ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Local rows | Dec 22 | 3,650.36 | 118.15 | 280.52 | 8,947.28 |
| Interleaved tiles | Dec 23 | 3,758.18 | 119.56 | 272.47 | 8,840.68 |
| Projection bundle | Dec 24 | **4,187.78** | 116.54 | **244.52** | 9,031.36 |
| SSM ownership | Dec 25 | 3,944.47 | **124.67** | 259.60 | 8,473.42 |
| Direct routing | Dec 25 | 4,035.67 | 124.64 | 253.74 | 8,469.22 |
| Row reassignment | Dec 25 | 4,141.81 | 124.44 | 247.23 | 8,475.61 |

The standard serving columns in the CSV are blank. The engine harness did
not measure aggregate server throughput, time to first token, time per output
token, inter-token latency, client end-to-end latency or their percentiles.
Raw phase rates and durations have separate columns. The fixed reference is
**Local rows**. The final row was 13.46% higher in prefill and 5.32% higher
in decode across runs with different builds and system states.

## Identify the slowest stage before moving work

All three systems work on the same request. Prefill partitions the sequence
by rows, attention and SSM by heads, and routed experts by ownership.
Decode splits expert projections across the three GPUs. Each prefill must
account for **48 layers × 1,024 rows × 10 expert selections = 491,520 slots**.
Check this sum across ranks. A lower count changes the workload.

1. **Check each link in both directions.** The first four configurations
   recorded 194 prefill exchanges and 75,214,848 bytes per link per direction.
   The last two recorded 242 and 76,001,280. Moving routing metadata added
   48 exchanges. A hard-coded check for 194 would reject a valid new layout.
   Match the counts and byte totals to the actual packet plan.
2. **Check sustained performance on each GPU.** After a power cycle, one iGPU
   delivered about 40 TFLOP/s on the same matrix workload that delivered
   about 55 on each peer. The previous projection configuration then reached
   only 3,408.88 tok/s. The cause remains unresolved. December 25 timing runs
   temporarily disabled CPU boost on the slower system under the high-performance
   power plan. Both comparison arms used the same setting. The original power
   plan was restored before the separate quality runs.
3. **Move whole SSM groups and preserve math order.** The original assignment
   gave the slower GPU six of 16 key heads. Swap that group with a four-head
   group, keeping all three value heads attached to each key head. Preserve
   the logical order of the three floating-point operands even after the
   physical owners change. Apply the mapping to prefill, ordinary decode
   and wide speculative verification. A swap without this correction changed
   generated tokens even when all ranks agreed with each other.

### Recheck the paired result

Use the same executable and compare the original and swapped plans on the
same three prompts. Each cell shows **original minus swapped prefill time**
in milliseconds. Positive values mean the swap saved time.

| Block | Run order within the pair | Prompt 1 | Prompt 2 | Prompt 3 |
| --- | --- | ---: | ---: | ---: |
| First | Original then swapped | 16.51 | 14.54 | 13.28 |
| First | Swapped then original | 12.80 | 13.78 | 20.33 |
| Second | Swapped then original | 14.56 | 13.14 | 12.68 |
| Second | Original then swapped | 15.49 | 14.96 | 13.99 |

Within each block, average the two savings for each prompt, then take the
median of the three averages. Full-precision values give 14.65 and 14.05 ms.
The larger of two control-only median absolute differences was 4.17 ms.
Full requests saved 29.25 and 22.77 ms by the same calculation, with one
individual request slower by 3.66 ms. The slower block's median prefill
duration corresponds to **3,949.27 tok/s**. The results table reports the
first swapped run separately because that build and configuration underwent
the independent quality check.

### Where phase gains did not settle the decision

- **Local rows** limited parts of the embedding and residual path to the
  sequence rows each rank needed. This avoided redundant computation and writes.
- **Interleaved tiles** combined short expert queues of up to 16 rows with
  64-row tiles from larger queues and a repacked SSM path. All six paired
  prefill comparisons improved. The experiment changed both paths together.
- **Projection bundle** combined projection tiling and weight access changes.
  A listener failed before the reverse control completed. On the variable-length
  quality workload, prefill P95 rose from 311.99 to 367.20 ms versus
  Interleaved tiles. The best fixed-length rate did not guarantee a better tail.
- **Direct routing** wrote received expert IDs and weights directly into
  local slots. All six prefill comparisons improved, saving 6.30 ms in the
  paired summary. Full requests took 3.52 ms longer.
- **Row reassignment** moved 32 of the slower GPU's 352 rows to the GPU
  with 320 rows, leaving tensor and expert partitions fixed. The three
  savings were 8.00, 2.83 and 5.99 ms. The difference between group medians
  was 6.14 ms, below the measured 21.58 ms control variation.

## Quality boundary

All six configurations scored 20/20 on arithmetic, 20/20 on inventory
tracking and 100/100 on a separate holdout. All matched the same ten-expert
reference token by token. Quality requests could stop early and were timed
separately. The last two configurations generated identical sequences over
10,234 tokens and 2,128 decode steps. Both differed from a separate production
reference on 40 of the 100 holdout cases despite unchanged scores. Production approval
remains open. These measurements cover one concurrent text request and one
fixed prompt length.

[Back to Ryzen](../../README.md)
