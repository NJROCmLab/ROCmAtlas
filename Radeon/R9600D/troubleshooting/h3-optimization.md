# MiniMax-H3 optimization on 16 Radeon AI PRO R9600D GPUs

**Field notes and upstream contribution map · December 2026 · gfx1201 · 32 GB per GPU**

A first-frame failure, a slow collective and a drifting background call for different tests. Start with the symptom below. Each case links the measurement to its timing boundary and identifies what still needs verification.

| Question | Finding | Evidence |
| --- | --- | --- |
| Why did first-frame encoding fail? | Two image-level solver overrides reproduced the error. Removing both restored both FP32 shapes on one GPU. | [Weight-free probe and controls](h3-first-frame.md) |
| Does disabling P2P help? | AllToAll improved 8.93× on one stack. On another stack, median request time fell 6.93% while total launch-to-file time increased. | [RCCL comparison](h3-rccl.md) |
| How much did the four-step sparse kernel save? | The same-batch generation median fell from 81.191 to 79.509 s. All six formal MP4 hashes matched. | [LightX2V kernel and affinity tests](h3-lightx2v.md) |
| Which parts of an H3 request changed? | At 832 × 480 the G16 20-step median went from 92.560 to 36.627 s with combined changes, including 13 block-reuse steps. | [Serving and quality checks](h3-inference.md) |
| Is a fast clip ready to ship? | 30/30 four-step requests finished under 20 s. Twenty still needed review. Two 45 s raw assemblies took 426.374 and 433.003 s after readiness. | [Ten scenes](h3-scenes-results.csv) · [Shot timings](h3-shots-results.csv) |

Use the [published LightX2V deployment](../minimax-h3/lightx2v.md) for a pullable image and runnable service. It uses a separate four-step first/last-frame workload. The case studies here document measured local configurations and do not add a deployment image.

## Upstream contribution map

The following are proposals. A matching GPU architecture alone does not establish that an upstream release has the same behavior.

| Destination | Smallest useful contribution | Evidence to add before a code change |
| --- | --- | --- |
| [vLLM-Omni H3](https://github.com/vllm-project/vllm-omni/pull/12552) | Add the R9600D solver matrix and single-frame test to the existing gfx1201 discussion. Follow with per-rank step accounting and a full audio-video smoke test. | Run an unmodified checkout with clean solver settings. Test the temporal guard against multi-frame and history cases. |
| [MIOpen in rocm-libraries](https://github.com/ROCm/rocm-libraries/tree/develop/projects/miopen) | Document how disabled solver families affect these two FP32 shapes. Attach [56 operator checks](h3-conv-results.csv) and the [reproducer](h3-conv-probe.py). | File a missing-solver defect only if clean defaults still fail on a supported build. |
| [LightX2V](https://github.com/ModelTC/LightX2V) | Submit CPU affinity guidance and the 109,540-token SLA benchmark separately. Prototype a guarded full-tile K load. | Retain empty-row and invalid-index handling, compare multiple seeds, then alternate cold launches. |
| [RCCL](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl) and [rccl-tests](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl-tests) | Report topology-sensitive AllToAll performance with both transport policies. | Pin the same loaded RCCL for both tests, sweep sizes and repeat the application's actual collectives. |
| [AITER](https://github.com/ROCm/aiter/blob/main/aiter/ops/flydsl/fmha_kernels.py) | Add a gfx1201 FP8 attention shape and numerical regression test. Existing FlyDSL kernels supplied the compute path. | Test variable lengths, scales, padding and memory pressure against BF16. Keep distributed orchestration in the runtime. |
| [ROCm runtime](https://github.com/ROCm/rocm-systems) and driver maintainers | Reuse the [MES completion investigation](mes-pipe1/mes-pipe1-tlb-completion.md) for queue-health triage. | Separate firmware status, kernel observation and user-space failure. Do not package diagnostic instrumentation as a driver fix. |

## Two useful boundaries for AMD kernel work

**FP8 attention.** A local H3 path used batch one, BF16 inputs, head size 128, non-causal attention without joint inputs and a four-rank sequence group. It reduced K and V maxima separately across the group, used common per-tensor scales, gathered packed FP8 bytes and cropped the padded suffix before a FlyDSL call. Gathering the full K/V changes peak memory. Test short tails and zero-valued tensors, inspect finite outputs and numerical error, and include scale synchronization, gathering and materialization in application timings. A single-kernel benchmark excludes those costs.

**Weight-only MXFP4.** On Dec 10, 96 paired groups exercised rank zero of a TP8 × Ring2 Pika run, block 0 MLP input projection, M/N/K = 7904/3584/5376. Merge the adapter in FP32, round to BF16, then pack E2M1 weights with E8M0 scales per 32 K elements. Inputs and outputs were BF16. The numbers include unpacking where applicable.

| Local implementation | Median ms | Allocated weights MiB | Layer peak MiB |
| --- | ---: | ---: | ---: |
| BF16 | 3.908 | 36.75 | 172.78 |
| Expand then GEMM | 4.009 | 9.76 | 182.54 |
| Fused prototype | 9.158 | 9.76 | 145.79 |

Relative output L2 error ranged from 10.45% to 11.08% over the four steps. Weight compression helped storage. Neither tested implementation improved latency. Use the shape for a future fused-kernel benchmark and keep BF16 as the control. These results do not characterize native MXFP4 hardware or establish a defect in an AMD library.

## Verify the published tables

Run `python3 h3-check.py` in this directory with Python 3.10 or newer. It uses the standard library to check the six CSVs, sample counts and selected summary statistics. The separate GPU probe requires ROCm PyTorch. Raw videos, third-party prompts, weights, machine identifiers, private logs and local environment files are excluded.

[Back to R9600D](../README.md)
