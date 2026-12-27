# MiniMax-H3 optimization on 16 Radeon AI PRO R9600D GPUs

**Field notes and upstream contribution map · December 2026 · gfx1201 · 32 GB per GPU**

A first-frame failure, a slow collective and a drifting background call for different tests. Start with the symptom below. Each case links the measurement to its timing boundary and identifies what still needs verification.

| Question | Finding | Evidence |
| --- | --- | --- |
| Why did first-frame encoding fail? | Two image-level solver overrides reproduced the error. Removing both restored both FP32 shapes on one GPU. | [Weight-free probe and controls](h3-first-frame.md) |
| Does disabling P2P help? | AllToAll improved 8.93× on one stack. On another stack, median request time fell 6.93% while total launch-to-file time increased. | [RCCL comparison](h3-rccl.md) |
| How much did the four-step sparse kernel save? | The same-batch generation median fell from 81.191 to 79.509 s. All six formal MP4 hashes matched. | [LightX2V kernel and affinity tests](../minimax-h3/benchmarks/h3-lightx2v.md) |
| Which parts of an H3 request changed? | At 832 × 480 the G16 20-step median went from 92.560 to 36.627 s with combined changes, including 13 block-reuse steps. | [Serving and quality checks](../minimax-h3/benchmarks/h3-inference.md) |
| Is a fast clip ready to ship? | 30/30 four-step requests finished under 20 s. Twenty still needed review. Two 45 s raw assemblies took 426.374 and 433.003 s after readiness. | [Ten scenes](../minimax-h3/benchmarks/h3-scenes-results.csv) · [Shot timings](../minimax-h3/benchmarks/h3-shots-results.csv) |

For the 45-second films, see the [HyperFlow replay kit, ComfyUI graphs and verification results](../minimax-h3/README.md). The first boat assembly and selected ending have separate timing records.

Use the [published LightX2V deployment](../minimax-h3/lightx2v.md) for a pullable image and runnable service. It uses a separate four-step first/last-frame workload. The case studies here document measured local configurations and do not add a deployment image.

## Upstream contribution map

### P0 submission tracker

Checked **2026-12-26 at 12:22 UTC**. Two comments on existing pull requests and one documentation issue were posted by [@hxhbluestar](https://github.com/hxhbluestar). No follow-up replies were visible at this check. The status column describes the upstream discussion. Local validation alone does not establish acceptance.

| Upstream submission | What we verified on R9600D | Status and next decision |
| --- | --- | --- |
| [vLLM-Omni #12552 · review reply](https://github.com/vllm-project/vllm-omni/pull/12552#discussion_r5059759829) | The API process changed both convolution filters before worker startup. Both two-GPU H3 runs produced decodable video and audio after environment setup. | PR open, [review thread](https://github.com/vllm-project/vllm-omni/pull/12552#discussion_r4973681379) unresolved. Await feedback on preserving explicit settings and testing imports separately from dispatch. |
| [LightX2V #1881 · PR comment](https://github.com/ModelTC/LightX2V/pull/1881#issuecomment-8092424346) | One pipeline stage fit the gfx1201 shared-memory limit and passed two H3 attention replays. | PR open. Asked whether to submit a separate gfx1201 forward configuration. The K-load change remains on hold. |
| [MIOpen #18461 · documentation issue](https://github.com/ROCm/rocm-libraries/issues/18461) | Two inherited zero values excluded all usable algorithms for two FP32 Conv3d shapes. Removing either filter restored both shapes. | Issue open in Backlog. Await guidance on adding a diagnostic to [Filtering by algorithm](https://github.com/ROCm/rocm-libraries/blob/67fd6617fcc4a3bbf58c91acf2d332c1189d5051/projects/miopen/docs/how-to/debug-log.rst#L197-L224). |

#### vLLM-Omni · import behavior and video smoke test

Filter pairs below use `MIOPEN_DEBUG_CONV_GEMM` / `MIOPEN_DEBUG_CONV_DIRECT` order. With vLLM 0.35.0 and `TORCH_SDPA`, [parent 6d88ba7e](https://github.com/vllm-project/vllm-omni/commit/6d88ba7eefda34c0251d502d97677e2159eaa0e1) preserved explicit `0/1` and `1/0` in fresh processes. [PR head 13f90260](https://github.com/vllm-project/vllm-omni/blob/13f90260bb77de963d9049701d53435a58289659/vllm_omni/diffusion/attention/backends/utils/fa.py#L107-L112) changed both pairs to `1/1`. An audit hook traced the writes to package discovery in the API process. Both workers inherited `1/1` whether the launcher started with `0/0` or both unset. The [base image](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/docker/Dockerfile.rocm#L343-L346) already sets both to zero, so `setdefault` alone would preserve those zeros.

The full-video check used MiniMax-H3 Base FL2VA, two GPUs, BF16, one first frame, seed 1101, 1344 × 768, 124 frames and 20 requested steps. Both launches unset the filters. The non-root PR run initially failed at AITER GroupNorm. A fresh writable `AITER_JIT_DIR` let both workers load the gfx1201 build.

| Successful run | Service ready (s) | First request (s) | Launch to response (s) |
| --- | ---: | ---: | ---: |
| Stock 0.34.0 | 98.139 | 996.937 | 1095.230 |
| PR 13f90260 with writable JIT directory | 113.390 | 993.295 | 1106.833 |

Both H.264/AAC files decoded fully. The native progress logs reached 20/20 without an independent forward counter. Twelve targeted tests passed. Runtime versions and VAE paths differed, and each configuration completed once. These timings cannot establish a speedup.

#### LightX2V · forward launch and numerical check

[Main e56d2819](https://github.com/ModelTC/LightX2V/tree/e56d2819d7e452c4cc532c73795d17e441081358) and [PR 743cc5c9](https://github.com/ModelTC/LightX2V/blob/743cc5c9356ae3612cba891b3ce541b6c75db6d9/lightx2v/common/ops/attn/kernels/sla_kernel.py#L375-L400) reproduced the same limit. For the BF16 `SlaTritonOperator` pointer forward, hold 128 × 128 tiles, head dimension 128 and eight warps fixed. Triton 3.8.0 required 160 KiB at three stages and 96 KiB at two, above the 64 KiB device limit. One stage ran on each of two GPUs tested independently. The six configuration tests passed twice.

Two 109,540-token, four-head H3 captures used masks rebuilt with `get_block_map` at a 0.15 keep ratio. Against FP32 over the same keys, all 112,168,960 output values met `atol=rtol=0.02`. Relative L2 errors were 0.173% and 0.167%. The default launch failed, so it provides no timing baseline. The [earlier K-load experiment](../minimax-h3/benchmarks/h3-lightx2v.md) is separate and has no upstream submission.

#### MIOpen · process-local diagnostic

MIOpen 3.6.0, two GPUs tested independently, FP32 NCDHW inputs `[1, 3, 3, S, S]` with `S = 130, 258`. Each process used a fresh user cache. The packaged system FindDb was unreadable in this image. The [issue](https://github.com/ROCm/rocm-libraries/issues/18461) includes the driver command. The [PyTorch probe](h3-conv-probe.py) requires no model weights.

| GEMM / DIRECT | PyTorch checks passed | Driver checks passed | Driver result |
| --- | ---: | ---: | --- |
| 0 / 0 | 0/16 | 0/4 | No suitable algorithm, exit 7 |
| unset / 0 | 16/16 | 4/4 | `GemmFwdRest` |
| 0 / unset | 16/16 | 4/4 | `ConvDirectNaiveConvFwd` |
| unset / unset | 16/16 | 4/4 | `GemmFwdRest` |

For an isolated retry, prefix the workload command with `env -u MIOPEN_DEBUG_CONV_DIRECT -u MIOPEN_DEBUG_CONV_GEMM`. Check the original reason for the filters before changing deployment defaults. The request is limited to troubleshooting documentation.

### Other proposals

| Destination | Smallest useful contribution | Evidence to add before a code change |
| --- | --- | --- |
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
