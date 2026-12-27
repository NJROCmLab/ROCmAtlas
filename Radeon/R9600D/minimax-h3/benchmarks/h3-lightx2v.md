# LightX2V on R9600D | CPU placement and sparse K loads

**Two independent comparisons, one fixed prompt.** On 16 GPUs, local CPU affinity reduced median generation time by 7.87% in one campaign. With affinity fixed, changing the Triton K load reduced it by another 2.07% against a newly measured control in a second campaign. Keep the controls separate.

[12 formal requests](h3-sla-results.csv) · [Benchmarks](README.md) · [Case index](../../troubleshooting/h3-optimization.md) · [Separate first/last-frame deployment](../lightx2v.md)

## What the measurements cover

2026-12-15, 16 × AMD Radeon AI PRO R9600D, gfx1201, 32 GB per GPU, two NUMA nodes. Local LightX2V inference build, MiniMax-H3 Base with FL2V Turbo 768p four-step SLA BF16 LoRA. **Text-only** audio-video input, portrait 768 × 1344, 362 frames at 24 fps, seed 42, video/audio shift 6/3. TP4 × SP4, target sparsity 85%, P2P disabled. AdaLN caching stayed on. Condition, request and feature reuse stayed off. The exact deployed source revision and Triton package pin remain unverified. The linked upstream sources below identify review targets only.

Each configuration used a fresh service, one excluded warmup and three serial requests. Times below are medians in seconds. Generation ends before codec work. Pipeline includes the codec. Client time includes receiving the result. The CSV retains individual stage readings. Medians of individual stages need not sum to the median total.

| Campaign | CPU placement | K load | DiT | Generation | Client |
| --- | --- | --- | ---: | ---: | ---: |
| Affinity | All allowed CPUs | Masked | 75.733 | 88.069 | 90.518 |
| Affinity | Local node | Masked | 68.844 | 81.137 | 83.727 |
| Loads | Local node | Masked | 68.830 | 81.191 | 83.489 |
| Loads | Local node | Full-block branch | 67.197 | 79.509 | 81.957 |

All six formal MP4 hashes matched within each comparison. One input and fixed run order limit generalization. In a later batch the full-block baseline measured 82.143 s. Alternate configurations across restarts before claiming a distribution shift.

## Reproduce the comparisons

1. Map each visible render device to its PCI NUMA node and the process's allowed CPU set. Split ranks by the devices they actually own. This run had eight ranks per node. Use the intersection of the node CPU list with the allowed set. Avoid changing host-wide affinity. Check the effective mask for every process after launch.
2. Hold the model, prompt, seed, parallel layout, warmup and network settings fixed. Compare all allowed CPUs with a node-local mask. The affinity campaign ran the local group first. Repeat in reverse order to expose startup effects.
3. Retain node-local placement. Run the masked control first and the full-block variant second. Only the control warmup captured the first step at blocks 0 and 24 on rank zero. Formal generation times were 84.677 / 81.191 / 80.847 s versus 81.447 / 78.744 / 79.509 s.
4. For a kernel-only replay, start with BF16 Q/K/V shape `[1,4,109540,128]` and a lookup table of shape `[1,4,856,256]`. Select 256 key tiles per 128-query group. Two 64-query tasks share each lookup row using integer division by two. Use four warps and one stage. The 64-key geometry has 1,711 full tiles and one tail with 36 valid rows.

The isolated change removed K masking for complete, valid tiles. V loads, lookup order, softmax and reductions stayed fixed. The same-batch median of 14 GPU samples across two captured layers went from **91.840 to 87.339 ms**. Lookup construction and communication were outside that timer. A synthetic replay checks semantics and timing sensitivity. It cannot reproduce the captured values exactly.

## What to propose upstream

Target the [SLA forward kernel](https://github.com/ModelTC/LightX2V/blob/e56d2819d7e452c4cc532c73795d17e441081358/lightx2v/common/ops/attn/kernels/sla_kernel.py#L45-L58) with a benchmark and an opt-in inference change. Reconcile it with the [empty and invalid block handling in #1859](https://github.com/ModelTC/LightX2V/pull/1859). The measured prototype assumed a valid lookup table. Its tail-only guard is insufficient for a general implementation.

- Validate the tile index before computing a load. Use a wide integer type for offsets. Only allow the unmasked branch when `0 <= tile < L // 64`. A partial tile requires both a valid index and a per-row mask.
- Check lengths 63, 64, 65 and 109540, invalid indices, empty rows and an all-masked row. Compare outputs and log-sum-exp against the upstream reference. Preserve defined empty-row behavior and exercise the unchanged training path.
- Submit affinity guidance separately. Check the [runner](https://github.com/ModelTC/LightX2V/blob/e56d2819d7e452c4cc532c73795d17e441081358/lightx2v/models/runners/minimax_h3/minimax_h3_runner.py#L757-L763) and [VAE partitioning](https://github.com/ModelTC/LightX2V/blob/e56d2819d7e452c4cc532c73795d17e441081358/lightx2v/models/video_encoders/hf/minimax_h3/video_vae.py#L1370-L1376) before proposing decode scheduling changes. They already cover audio-first scheduling and rank-zero load balancing in relevant paths.
