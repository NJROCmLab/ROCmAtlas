# MiniMax-H3 on R9600D | Count the work behind each request

[Benchmarks](README.md) · [Case index](../../troubleshooting/h3-optimization.md) · [36 railway requests](h3-serving-results.csv) · [90 scene tests](h3-scenes-results.csv) · [18 long-form shots](h3-shots-results.csv)

These are measurements of local ROCm integrations on a server with 16 AMD Radeon AI PRO R9600D GPUs (gfx1201, 32 GB each). The Base experiments used a vLLM-Omni 0.34.0 runtime with local overlays, PyTorch 2.13.0 and ROCm 10.0.0. The short-step variants use different weights and schedules. No model files, deployment image or production patches are distributed here.

## 1. Separate step count, reuse and placement

On 2026-12-07 we tested MiniMax-H3 Base FL2VA single-frame input at 832 × 480, 124 frames, 24 fps. Fixed railway prompt and first frame, seed 1101, `res_multistep`, video/audio shifts 12/3, guidance 1, BF16 weights. Each data point is the median of three serial first requests, one per fresh server, zero generation warmups. Existing compiler caches were allowed. Request time runs from submission to complete MP4 after readiness. The [CSV](h3-serving-results.csv) keeps launch-to-clip and pipeline timings separate.

| GPUs | Control (s) | Cache10 (s) | Tuned (s) | Tuned TP × Ulysses × Ring | Resident blocks |
| ---: | ---: | ---: | ---: | --- | ---: |
| 2 | 258.453 | 142.399 | 86.508 | 2 × 1 × 1 | 16 |
| 4 | 168.176 | 91.023 | 58.891 | 2 × 1 × 2 | 16 |
| 8 | 116.199 | 65.019 | 44.365 | 4 × 1 × 2 | 32 |
| 16 | 92.560 | 71.138 | 36.627 | 4 × 1 × 4 | 32 |

- **Control** disables approximate block reuse. On 16 GPUs it already uses FP8 Ring4 attention. Elsewhere `unflagged` means the three tracked FP8 switches were off.
- **Cache10** enables Cache-DiT with one initial compute block, zero trailing compute blocks, four warmup steps, residual threshold 0.24, at most ten cached steps and two consecutive cached steps.
- **Tuned** uses the same leading/trailing block counts, three warmup steps, threshold 0.29, at most fourteen cached steps and four consecutive cached steps. TaylorSeer was disabled for both policies. The selected runs recorded 13 reuse steps. Local FP8 attention on two GPUs and Ring2 on four or eight GPUs accompanied the layout changes. The 16-GPU configuration used 32 resident blocks, FP8 Ring4 attention, text TP8 and 16 VAE ranks.

The **2.53×** 16-GPU ratio measures a bundle. It cannot identify an FP8-only or VAE-only speedup. Separate instrumented requests measured DiT 57.896 → 21.894 s and video decode 22.221 → 2.917 s, with total requests of 92.205 → 36.555 s. These single profiles are outside the three-trial medians. A 20-step schedule with partial block reuse is computationally different from 20 dense evaluations.

## 2. Validate media and timing independently

Same ten scene labels, three fresh services per scene and profile, 124 frames at 24 fps. The [scene table](h3-scenes-results.csv) preserves individual times. Run numbers within a scene describe the order in the corresponding record. All times exclude subsequent interpolation. Profiles differ in model, size and steps.

| Date | 16-GPU profile | Size | Median / max (s) | Strict time target | Under target |
| --- | --- | --- | ---: | ---: | ---: |
| Dec 7, 2026 | base20, tuned | 832 × 480 | 36.529 / 36.805 | 40 s | 30 / 30 |
| Dec 8 | flash8, HyperFlow Flash 13.7B | 1344 × 768 | 29.465 / 30.462 | 30 s | 27 / 30 |
| Dec 9 | pika4, Pika Turbo | 832 × 480 | 19.015 / 19.161 | 20 s | 30 / 30 |

For Pika, TP8 × Ring2 split prompt and keyframe encoding across two eight-rank groups. The video VAE used 12 ranks with parallel audio, direct gathering and the Simple communication protocol. Shift 6/3, seed 1101. The railway first-request median was 18.988 s across three restarts. GPU interpolation to 48 fps took another 7.756 s median across the ten scenes. **20 of 30** Pika outputs raised review flags. A clear screen is not human approval. Blank screen columns indicate that a common quality rule was unavailable for that profile.

The separate 2026-12-08 **31B** HyperFlow railway experiment measured 19.641 s at 480p and 33.816 s at 768p over three restarts per size. It executed [50, 2, 2, 2, 50, 2, 50, 50] active blocks by step. Keep these speed trials distinct from Flash and the full-depth eight-step schedule below.

### A repeatable quality gate

On 2026-12-10 a dense BF16 reference with TP2 and a TP2 × Ulysses2 candidate shared one rain scene, the same first frame, seed 1101 and Base revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`. Both recorded step indices 0–19 on their respective ranks. The original audit remained **REVIEW** pending reference sign-off. This pair does not validate the cached runs above.

1. Bind each output to the request, model revision, input hashes, actual rank set and completed forwards. Require every rank to report the ordered indices for that request. Count each logical step once and record how many blocks ran.
2. Decode all frames and audio. Verify 1344 × 768, 124 real frames, 24 fps, monotone timestamps and non-silent 32 kHz stereo AAC. Compare only matching color representations and timestamps.
3. FFmpeg 4.4.2 reported SSIM-All 0.992469, SSIM-Y 0.990806 and mean PSNR 45.64 dB. Five-scale full-frame gray8 MS-SSIM was 0.996264 (OpenCV 5.1.0, 11-pixel Gaussian window, sigma 1.5). Inspect the worst individual frame 68 and the worst half-second of temporal error, frames 75–86, **3.125–3.625 s**.
4. Freeze project thresholds using accepted repeats and known defects, then validate on held-out scenes. Keep confirmed defects, missing evidence and pending visual review separate. Only signed-off passes count toward usable output.

## 3. Extend to 45 seconds without hiding editing time

[Per-shot record](h3-shots-results.csv) for two independent G16 runs. Both use a merged 31B HyperFlow eight-step model, TP4 × Ring4, Ulysses 1, text TP8, 16-rank tiled video VAE and seed 1101. All 50 DiT blocks stay resident. Four linear projections per block use FP8 weights. Compact AdaLN tables depend on the time schedule, weights and TP layout. Rebuild them when those change. FP8 attention uses the local FlyDSL integration.

Each shot renders 124 frames. Keep 120 at 24 fps and overlap native audio by 150 ms. Nine requests give 1,080 output frames and 72 logical steps. For marked shots only, pool 2 × 2 spatial positions within each time slice during steps 1–3 in blocks 3–46 inclusive (zero-based blocks). Preserve prefix tokens. Restore the full grid for blocks 47–49. In one trace the target grid dropped from 37,296 to 9,324 tokens with all 2,590 prefix tokens intact. The remaining five steps use the full grid.

| Run | Pooled shots (one-based) | DiT sum | Request sum | Ready service to raw assembly | Launch to raw assembly |
| --- | --- | ---: | ---: | ---: | ---: |
| Studio, Dec 13 | 2, 3, 7, 9 | 355.645 s | 422.566 s | 426.374 s | 513.416 s |
| Boat first pass, Dec 14 | 1, 2, 3, 6, 7, 9 | 353.789 s | 428.477 s | 433.003 s | 513.782 s |

Studio used a single first frame per shot, Euler, shifts 12/3 and guidance 1.0. Its local decoder output adapter was active on shots 1, 4, 6 and 8 (rank 128, scale 0.48). An earlier six-pooled-shot run reached 414.695 s but showed background drift. The later version kept more shots full resolution. The earlier 734.897 s request sum involved other prompt and configuration changes, so it is a project milestone, not a controlled kernel comparison.

Studio subtitles, audio alignment and title work extended the clock from first submission to 608.036 s, or 695.078 s including startup. The workflow through QA took 788.396 s. Boat used first and last frames. Its replacement ending, local interpolation at joins and audio repair happened later. The table covers the original nine renders only. Stage timers can overlap, especially video and audio decode. Never sum them to reconstruct wall time.

### Editorial trials before the continuous runs

On Dec 12 a two-shot 10 s edit used 97.021 s of request time including one reused shot. A fresh warm replay of the shared shot put the pair at 97.156 s. A 15 s edit combined a four-step opening with two eight-step shots. Anchoring the join to an actual output frame reduced the measured 10 s boundary luma difference from 60.738 to 3.017 on a 0–255 scale. The 30 s paper scene still showed torn edges in its opening. The 20-step opening remained the visual reference. Partial replacement estimates of 141.349 / 287.788 / 423.962 s for 15 / 30 / 45 s include reused clips and cannot establish fresh end-to-end latency.
