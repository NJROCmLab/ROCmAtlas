# Early Native ATOM Precursor Experiments

These files are retained to preserve the complete early GLM-5.2 investigation. Their native engine initializes under `atom/model_engine` and is distinct from the later vLLM engine. In this table, paths are relative to `raw/early-native-precursor/`.

| Evidence | Configuration or change | Outcome |
| --- | --- | --- |
| [standard_fp8_tp4.log](raw/early-native-precursor/standard_fp8_tp4.log) | TP4, FP8 KV/index, online `ptpc_fp8` | HIP OOM during loading; no readiness |
| [standard_fp8_tp8.log](raw/early-native-precursor/standard_fp8_tp8.log) and [.status](raw/early-native-precursor/standard_fp8_tp8.status) | TP8, FP8 KV/index, online `ptpc_fp8`, graphs | Unsupported MoE heuristic `block_m=16`; exit status 1 |
| [latest_standard_tp8_bf16.log](raw/early-native-precursor/latest_standard_tp8_bf16.log) | TP8, BF16 KV, prefix cache, graph path | Model loading/tuning evidence; no startup-complete marker or complete benchmark |
| [latest_standard_tp8_bf16_eager.log](raw/early-native-precursor/latest_standard_tp8_bf16_eager.log) | TP8, BF16 KV, eager | Startup complete and HTTP 200 requests; [benchmark_eager_isl1000_osl1024_c1.log](raw/early-native-precursor/benchmark_eager_isl1000_osl1024_c1.log) stops at main-run start and contains no completed result |
| [nightly_standard_tp8_ptpc_eager.log](raw/early-native-precursor/nightly_standard_tp8_ptpc_eager.log) | TP8, eager, FP8 KV/index, online `ptpc_fp8` | Startup then request-time unsupported `block_m=16`; empty [smoke JSON](raw/early-native-precursor/nightly_standard_smoke.json); server status 143 |
| [nightly_standard_tp8_nativefp8_eager.log](raw/early-native-precursor/nightly_standard_tp8_nativefp8_eager.log) | Native checkpoint FP8, no online quant config, eager, FP8 KV/index, prefix cache off | Startup complete; [model-list JSON](raw/early-native-precursor/nightly_standard_models.json) names GLM-5.2 and owner atom; [smoke JSON](raw/early-native-precursor/nightly_standard_nativefp8_smoke.json) records 16 completion tokens; server status 143 |
| [nightly_mtp_tp8_nativefp8_eager.log](raw/early-native-precursor/nightly_mtp_tp8_nativefp8_eager.log) and [final server log](raw/early-native-precursor/nightly_mtp_tp8_nativefp8_eager_final.log) | Same native FP8 eager path, MTP3 | Startup complete; [smoke JSON](raw/early-native-precursor/nightly_mtp_nativefp8_smoke.json) records 33 completion tokens; initial server status 143 |
| [nightly_mtp_benchmark_glm52.log](raw/early-native-precursor/nightly_mtp_benchmark_glm52.log), [glm52.json](raw/early-native-precursor/glm52.json), [.status](raw/early-native-precursor/nightly_mtp_benchmark_glm52.status) | Random 1000/1024, concurrency 1, infinite offered request rate, 10 prompts, one warmup | Benchmark status 0; 10 completed; 10260 generated tokens; 19.1877 output tok/s, 37.8892 total tok/s, TTFT 339.5679 ms, TPOT 51.8345 ms, ITL 166.0873 ms; acceptance length 3.1285, rate 70.9489% |

Server status 143 is consistent with SIGTERM termination and does not establish a failed smoke test. The MTP benchmark is associated by filenames and adjacent native logs; its client targets `localhost:8000`, while native engine kwargs list internal port 8006. The archived files do not preserve the complete port-routing/launch arrangement, so native benchmark association is not independently proven by the client `backend=vllm` label. Native smoke output contains code-like text; no accuracy reference or acceptance threshold is archived.

The `nightly_glm5_offline_dpattn_ep_tp8` log/status initialize `/data/models/GLM-5-FP8`, despite being stored in the GLM-5.2 workspace. They are **GLM-5-only and excluded**, including their `group_size=128` failure. This archive has no independently verified GLM-5.2 offline evaluation.

[Back to native results](README.md)
