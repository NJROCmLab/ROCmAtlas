# GLM 5.2 FP8 TP8 with vLLM and the ATOM plugin

Historical GLM-5.2-FP8 serving evidence from July 30 through August 14, 2026. The August deployments explicitly run **vLLM with the ATOM plugin and AITER backends**. They are different from native ATOM. Early native ATOM precursor experiments are archived separately in the native recipe.

This archive records existing results; it does not claim current-host reproduction, model quality acceptance, or a measured best deployment. The original files retain their original language and bytes. [SHA256_MANIFEST.csv](results/SHA256_MANIFEST.csv) records every copied source path, recipe-relative path, size and SHA-256.

## Validation and identity

| Field | Evidence and boundary |
| --- | --- |
| Status | Historical deployment and benchmark evidence; imported by static inspection on 2026-11-12 |
| Target family | MI308X historical workspace (`codex_glm52_mi308x_20260730`); logs report gfx942 and approximately 192 GiB per GPU. These facts alone do not uniquely establish the historical GPU SKU. |
| Parallelism | August vLLM: TP8, PP1, DP1; July native attempts include TP4 and TP8. |
| Model | `/data/models/GLM-5.2-FP8`; July vLLM served alias `glm-5.2-fp8`; August 7–9 served alias `GLM-5.2-FP8`. |
| Model metadata | [Observed config](results/raw/GLM-5.2-FP8/config.json): `GlmMoeDsaForCausalLM`, `glm_moe_dsa`, 78 layers, `max_position_embeddings=1048576`, one next-token prediction layer. The observed config is not proof that all historical runs used identical weight bytes. |
| Precision | Stored FP8 e4m3, dynamic activation scheme, block size 128×128; model dtype BF16. August vLLM logs infer `quantization=fp8`, compute dtype BF16 and FP8 KV cache. July native BF16-KV and online PTPC-FP8 attempts are separate conditions. |
| Framework | vLLM `0.22.1.dev0+g0b3ba88f1.d20260711`, ATOM plugin speculative decoder compatibility patch, AITER linear/MoE backends. Native ATOM source commit is not pinned by these archived logs. |
| Historical container | Backup metadata for `/codex_glm52_vllm_20260807` names `rocm/atom-dev:vllm-v0.22.0-nightly_20260711-GLM5.2`, local image ID `sha256:16a30dd760225246987940e8ca5e977b608dfcaff670da57f6f02577e4b02408`, created `2026-08-07T15:46:56.608459328Z`; bind mount `/volumes/oss2/models` → `/data/models`. A local image ID is not a registry manifest digest. |
| Metadata provenance | Original `/volumes/oss2/models/backup_glm52_before_ascend_alignment_20260809_081655/container_inspect.json` was read selectively. Its raw Docker inspection and environment are deliberately excluded. The [original launch command](results/raw/backup_glm52_before_ascend_alignment_20260809_081655/original_vllm_command.txt) is preserved. |
| Unknowns | Historical exact GPU SKU attestation, CPU/RAM, OS/kernel, driver/ROCm version, topology, complete Python dependency lock, ATOM/AITER commits, weight revision and full weight hashes. Image tag text is not a verified ROCm version. |
| New execution | No GPU workload, endpoint request, deployment or performance measurement was executed during this import. |

## August deployment configurations

All rows below initialize `/data/models/GLM-5.2-FP8` using vLLM plus the ATOM plugin. The startup logs contain a nonfatal `triton_kernels.matmul_ogs` import error and AITER missing tuned-config fallbacks; later readiness confirms that those messages did not prevent these particular startups.

| Run and original log | Context limit | Batched token limit | Max sequences | MTP tokens | Execution | Observed outcome |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| [August 7](results/raw/codex_glm52_vllm_20260807.log) | 131072 | 65536 | 128 | 2 | Compiled, FULL_AND_PIECEWISE graphs | Application startup complete, line 32299 |
| [Recovery, filename August 8](results/raw/glm52_recovery_20260808.log) | 131072 | 65536 | 128 | 2 | Compiled, FULL_AND_PIECEWISE graphs | Log timestamps are August 9; application startup complete, line 32213 |
| [Aligned, August 9](results/raw/glm52_amd_aligned_20260809.log) | 65536 | 8192 | 64 | 1 | Eager | Application startup complete, line 27755 |

Common settings: TP8, FP8 KV, block size 128, prefix cache enabled, chunked prefill enabled, AITER linear and MoE backends, tool parser `glm47`, reasoning parser `glm45`, automatic tool choice and OpenAI chat-template content format. August 7 and recovery explicitly use GPU memory utilization 0.8. The aligned log does not list that option among its non-default arguments; do not assign 0.8 to that run without further evidence.

The exact August 7 command is archived above. The readable [optimized MTP3 launch script](results/raw/glm52_opt_20260813/launch_glm52_optimized_mtp3.sh) preserves the later complete command and environment assignments. It uses hard-coded historical paths and appends to an existing log; review and adapt it before any authorized reproduction. The original scripts `/volumes/oss2/models/launch_glm52_amd_aligned_20260809.sh` and `/volumes/oss2/models/backup_launch_glm52_prefix_cache_on_20260810_180802.sh` were not readable by the importing user. They are not reconstructed or copied; no interactive sudo was attempted.

## July vLLM functional checks and benchmark

The [wrong-model response](results/raw/codex_glm52_mi308x_20260730/vllm_wrong_model_response.txt) returns HTTP 404 for `/data/models/GLM-5.2-FP8`; the [served-alias response](results/raw/codex_glm52_mi308x_20260730/vllm_right_model_response.txt) returns HTTP 200 for `glm-5.2-fp8` and fingerprint `vllm-0.22.1.dev0+g0b3ba88f1.d20260711-tp8-16203398`. A one-token response proves endpoint functionality, not quality.

[run_benchmarks_glm52.sh](results/raw/run_benchmarks_glm52.sh) uses `vllm bench serve`, backend `vllm`, `/v1/completions`, random prompts with requested input/output lengths, seed 12345, request rate 8 requests/s, output length 1024 and requested percentiles 95,99. It plans concurrency 1,8,16,32,64,128,256 crossed with input lengths 1000,3000,8000,12000,16000,32000,64000,128000 (56 points). Prompt count is `min(concurrency × 10, 256)`. The script computes a warmup variable but does not pass it; raw client namespaces record zero warmups, `random_range_ratio=0.0` and `ignore_eos=False`. Its ShareGPT path is inactive because the selected dataset is random.

The [July 31 summary](results/raw/bench_results_20260731_015733/benchmark_summary_glm52_atomvllm.csv) contains **21 completed points**, all matched to raw log metrics (five metric columns, zero differences at displayed precision): all eight lengths for concurrency 1 and 8, then the first five lengths for concurrency 16. The logs report **1520 successful requests, zero failed requests** across these points. The [22nd log, concurrency 16/input 32000](results/raw/bench_results_20260731_015733/input32000_output1024_conc16.log) has no completed benchmark result. The remaining planned points are absent from this directory; this suite is partial. The backend name identifies the benchmark client protocol; the functional fingerprint is the independent evidence for vLLM.

Every completed point is indexed below. Output length is 1024. TTFT is time to first token; TPOT excludes the first token; ITL is the reported inter-token latency. Latencies are milliseconds; output and total throughput are tokens/s. Total throughput includes prompt and generated tokens and must not be compared as decode throughput.

| Concurrency | Input tokens and raw log | Mean TTFT ms | Mean TPOT ms | Mean ITL ms | Output tok/s | Total tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | [1000](results/raw/bench_results_20260731_015733/input1000_output1024_conc1.log) | 203.52 | 17.83 | 25.83 | 55.42 | 109.54 |
| 1 | [3000](results/raw/bench_results_20260731_015733/input3000_output1024_conc1.log) | 506.32 | 19.58 | 26.24 | 49.79 | 195.64 |
| 1 | [8000](results/raw/bench_results_20260731_015733/input8000_output1024_conc1.log) | 1063.71 | 18.89 | 26.49 | 50.14 | 441.9 |
| 1 | [12000](results/raw/bench_results_20260731_015733/input12000_output1024_conc1.log) | 925.78 | 19.82 | 26.69 | 48.24 | 613.52 |
| 1 | [16000](results/raw/bench_results_20260731_015733/input16000_output1024_conc1.log) | 979.16 | 18.15 | 26.79 | 52.31 | 869.67 |
| 1 | [32000](results/raw/bench_results_20260731_015733/input32000_output1024_conc1.log) | 3966.44 | 14.95 | 27.39 | 53.09 | 1712.0 |
| 1 | [64000](results/raw/bench_results_20260731_015733/input64000_output1024_conc1.log) | 10092.69 | 19.73 | 28.45 | 33.8 | 2146.03 |
| 1 | [128000](results/raw/bench_results_20260731_015733/input128000_output1024_conc1.log) | 44413.16 | 24.71 | 30.62 | 14.69 | 1850.59 |
| 8 | [1000](results/raw/bench_results_20260731_015733/input1000_output1024_conc8.log) | 414.55 | 29.74 | 39.28 | 258.73 | 511.39 |
| 8 | [3000](results/raw/bench_results_20260731_015733/input3000_output1024_conc8.log) | 644.18 | 30.87 | 41.61 | 244.74 | 961.75 |
| 8 | [8000](results/raw/bench_results_20260731_015733/input8000_output1024_conc8.log) | 1770.36 | 33.59 | 48.52 | 216.94 | 1911.76 |
| 8 | [12000](results/raw/bench_results_20260731_015733/input12000_output1024_conc8.log) | 3583.94 | 43.46 | 57.82 | 167.66 | 2132.45 |
| 8 | [16000](results/raw/bench_results_20260731_015733/input16000_output1024_conc8.log) | 4668.53 | 48.93 | 66.04 | 146.12 | 2429.2 |
| 8 | [32000](results/raw/bench_results_20260731_015733/input32000_output1024_conc8.log) | 10411.99 | 74.53 | 100.87 | 93.96 | 3030.18 |
| 8 | [64000](results/raw/bench_results_20260731_015733/input64000_output1024_conc8.log) | 23767.24 | 140.76 | 199.12 | 48.36 | 3071.08 |
| 8 | [128000](results/raw/bench_results_20260731_015733/input128000_output1024_conc8.log) | 204690.46 | 202.03 | 297.43 | 19.66 | 2477.63 |
| 16 | [1000](results/raw/bench_results_20260731_015733/input1000_output1024_conc16.log) | 349.99 | 38.37 | 48.8 | 393.78 | 778.33 |
| 16 | [3000](results/raw/bench_results_20260731_015733/input3000_output1024_conc16.log) | 873.8 | 42.27 | 53.89 | 356.11 | 1399.39 |
| 16 | [8000](results/raw/bench_results_20260731_015733/input8000_output1024_conc16.log) | 2909.1 | 53.81 | 74.26 | 273.01 | 2405.86 |
| 16 | [12000](results/raw/bench_results_20260731_015733/input12000_output1024_conc16.log) | 4766.8 | 64.94 | 90.36 | 226.16 | 2876.44 |
| 16 | [16000](results/raw/bench_results_20260731_015733/input16000_output1024_conc16.log) | 6158.6 | 76.44 | 109.1 | 189.86 | 3156.48 |

The [standalone July 31 JSON](results/raw/vllm-infqps-concurrency1-GLM-5.2-FP8-20260731-013739.json) is a different run: concurrency 1, eight completed/zero failed requests, 8000 total input and 8192 total output tokens across eight requests (1000 input / 1024 output per request), infinite offered request rate, output throughput 58.2308 tok/s, total throughput 115.0968 tok/s, mean TTFT 194.3913 ms, mean TPOT 16.9996 ms and mean ITL 25.8213 ms. It records speculative acceptance length 1.5206 and acceptance rate 26.0301%; do not merge it with the 8 requests/s matrix.

Earlier suite attempts are preserved: [01:50:53 first log](results/raw/bench_results_20260731_015053/input1000_output1024_conc1.log) has model-repository lookup/HTTP 401 errors and no completed benchmark; [01:52:24 first log](results/raw/bench_results_20260731_015224/input1000_output1024_conc1.log) reports zero successful requests and Not Found responses. Each directory also contains an empty next-point log. They are failed/incomplete attempts, not performance results.

## Early native ATOM precursor reference

The earlier investigation workspace also contains native ATOM experiments.
They are archived separately under the [native recipe](../native-atom-fp8-tp8/results/early-native-precursors.md),
including TP4/TP8 failures, eager-mode smoke, and an MTP benchmark with incomplete
server-to-client association. They are not included in this vLLM matrix.

## August 13 optimization attempts

All six variants below use the same vLLM build with ATOM plugin, TP8, FP8 KV, GPU memory utilization 0.8, context limit 131072, 128 max sequences and enabled prefix/chunked prefill. All have startup-complete evidence. The logs do not provide a standalone matched comparative benchmark, so these startup outcomes do not establish a speedup or justify calling MTP3 optimal.

| Variant and raw server log | MTP tokens | Batched token limit | Outcome |
| --- | ---: | ---: | --- |
| [baseline_original](results/raw/glm52_opt_20260813/baseline_original/server.log) | 2 | 65536 | Startup complete |
| [mtp1](results/raw/glm52_opt_20260813/mtp1/server.log) | 1 | 65536 | Startup complete |
| [mtp2_batch131k](results/raw/glm52_opt_20260813/mtp2_batch131k/server.log) | 2 | 131072 | Startup complete |
| [mtp3](results/raw/glm52_opt_20260813/mtp3/server.log) | 3 | 65536 | Startup complete |
| [mtp4](results/raw/glm52_opt_20260813/mtp4/server.log) | 4 | 65536 | Startup complete |
| [final_mtp3](results/raw/glm52_opt_20260813/final_mtp3/server.log) | 3 | 65536 | Combined log contains restarts on August 14; startup succeeds for two of the three logged initialization sequences |

The [MTP3 script](results/raw/glm52_opt_20260813/launch_glm52_optimized_mtp3.sh) preserves AITER/shared-expert fusion, FlyDSL MoE sorting and quick-reduce environment settings. They are historical settings, not individually validated improvements. The [384K-context script](results/raw/glm52_opt_20260813/launch_glm52_longctx_384k.sh) sets max model length 393216 and omits speculative decoding; no corresponding long-context server log or completed benchmark was present in this directory. It is an unverified launch artifact.

## Archive boundaries and reproducibility

The 44 source artifacts include the accessible July vLLM investigation files, 22 logs and the 21-row summary from the partial July 31 matrix, both earlier failed suite attempts, the separate benchmark JSON, August startup logs, original August command, all six optimization server logs, two readable optimization scripts and the observed GLM-5.2 config. Empty files are preserved because they document incomplete attempts. `.gitignore` is scoped to this raw archive to retain `*.log` files.

Old `benchmark_summary_glm5.csv`, `benchmark_summary_glm5_tilelang.csv`, `glm5*.out`, and `atom_glm52.log` are excluded: the explicit model paths in the server logs identify GLM-5, not GLM-5.2. The separate `/volumes/oss2/models/benchmark_summary_glm52_atom_0828.csv` (56 rows; SHA-256 `aca76db6ac1af95e096946641964f603cf732231f945775e718f0f41debe6d04`) belongs to the native ATOM audit and is not copied or merged here. The similarly named CSV in another results directory is a different source.

No full weights, tokenizer vocabulary, Docker inspection/environment dump, shell history or credentials are included. The archive contains original historical paths and commands; obtaining the matching image, model revision, hardware identity and dependency pins remains necessary before treating it as a reproducible recipe. Prefix caching, random request distribution, speculative decoding, request rate and prompt count differ among runs; compare metrics only under matching conditions.
