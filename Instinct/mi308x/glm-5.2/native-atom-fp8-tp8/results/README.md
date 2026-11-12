# Complete Historical Results

All metrics here are historical node3 evidence. The 2026-11-12 ingestion ran
file and consistency checks only. Output throughput counts generated tokens;
total throughput includes input tokens. TTFT, TPOT, ITL, and E2E are in
milliseconds unless stated otherwise. TPOT excludes the first token.

Earlier experiments are kept in the [native precursor archive](early-native-precursors.md).
Their source-to-server association is limited and they are not merged into the
August/September canonical matrix.

## Coverage and provenance

The [canonical campaign CSV](canonical-campaigns.csv) indexes 134 source records:
111 complete, 20 zero-success failures, one incomplete progress log, and two
failed CSV-only repeats. Known successes total 18,241 and derived failures total
5,120 in that set; no counts are invented for the incomplete/stub cases.
These totals are campaign accounting, not a combined throughput measurement.

The [all-records CSV](all-benchmark-records.csv) additionally includes paired
September logs, unified-image validation, two long-context results, and two
standalone retry/smoke logs: 164 records (140 complete, 21 failed, one incomplete,
two failed stubs). **Artifact records are not independent runs**: the September
JSONs and their companion logs describe the same tests. Do not sum all-records
request counts. Source CSV mirrors are retained without adding duplicate rows.

| Archived campaign | Canonical records | Coverage and outcome |
| --- | ---: | --- |
| `atom-results/bench_results_20260827_064357` | 56 | 8 decimal input lengths x C1/8/16/32/64/128/256; 36 complete, 20 zero-success; 5072 completed requests |
| `atom-results/bench_results_GLM-5.2-FP8_20260828_015942` | 19 | Retry subset; all 256/256; 4864 completed requests |
| `atom-results/bench_results_GLM-5.2-FP8_20260829_192053` | 24 | 8 decimal input lengths x C64/128/256; all 256/256; 6144 completed requests |
| `atom-results/benchmark_isl1000_osl1024_c1` | 1 | 10/10 |
| `atom-results/benchmark_isl8000_osl1024_c1` | 1 | 10/10 |
| `atom-results/benchmark_isl1024_osl1024_c1` | 4 | Separate dated tests; 25/25 combined |
| `atom-results/glm52_baseline_20260921_1652` | 4 | Three completed JSONs, 168 requests; one incomplete 256K progress log |
| `atom-results/glm52_repro_20260921_1720` | 2 | Decimal 8000 input, C1/N10 and C64/N640; 650/650 |
| `atom-results/glm52_1m_verify` | 3 | All input 8000/C1/N10, 30/30; not actual 1M inputs |
| `september-sweep/sweep_node3_table_20260908_234730` | 16 | Binary 8K–128K contexts, 1148/1148 |
| `september-sweep/sweep_node3_256k_20260908_170528` | 2 | Two initial 256K points, 120/120 |
| `september-sweep/256k-rerun-181453-summary.csv` | 1 | Failed repeat, no valid metrics |
| `september-sweep/256k-rerun-191533-summary.csv` | 1 | Failed repeat, no valid metrics |

Paths in this table are relative to `raw/`. Additional full startup and failure
logs are archived but are not counted as completed benchmarks. Empty original
directories `benchmark_isl1000000_osl1024_c1`, `glm52_repro_20260921_1705`, and
`glm52_1m_probe` supplied no files and establish no test result.

## Two different summaries with the same filename

The [results-root summary](raw/atom-results/benchmark_summary_glm52_atom_0828.csv)
contains 56 rows matching August 27, including 20 failed points. Its name does
not make it an all-success August 28 scan. Failed rows have zero latency because
no request completed; those zero values are not valid latency measurements.

The [models-root summary](raw/models-summary/benchmark_summary_glm52_atom_0828.csv)
contains a different 56-row selection: 32 low-concurrency August 27 points and
24 high-concurrency August 29 points. All 504 populated metric cells in each
summary were checked against its corresponding logs. The summaries must not be
merged or swapped silently. Both are preserved byte-for-byte with distinct paths.

The successful models-root selection is shown in full below. Input lengths are
**decimal**, not powers of two. Target output length is 1024; actual output token
totals remain in the raw logs. Its low-concurrency points and high-concurrency
points come from different campaigns.

| Concurrency | Input tokens | Output tok/s | Mean TTFT ms | Mean TPOT ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1000 | 172.97 | 168.63 | 5.62 |
| 1 | 3000 | 188.37 | 416.36 | 4.91 |
| 1 | 8000 | 155.59 | 1025.18 | 5.43 |
| 1 | 12000 | 142.16 | 1562.14 | 5.52 |
| 1 | 16000 | 127.8 | 2106.63 | 5.77 |
| 1 | 32000 | 98.6 | 4490.98 | 5.76 |
| 1 | 64000 | 63.87 | 10194.54 | 5.72 |
| 1 | 128000 | 31.49 | 25626.59 | 6.76 |
| 8 | 1000 | 688.84 | 251.93 | 10.8 |
| 8 | 3000 | 568.95 | 644.11 | 12.88 |
| 8 | 8000 | 458.88 | 1549.15 | 15.65 |
| 8 | 12000 | 364.64 | 2455.49 | 19.23 |
| 8 | 16000 | 305.13 | 3113.32 | 22.93 |
| 8 | 32000 | 177.53 | 7273.15 | 37.67 |
| 8 | 64000 | 89.62 | 16891.8 | 72.28 |
| 8 | 128000 | 37.15 | 110769.95 | 104.84 |
| 16 | 1000 | 995.28 | 347.79 | 15.17 |
| 16 | 3000 | 775.29 | 861.8 | 19.17 |
| 16 | 8000 | 552.51 | 2102.74 | 26.02 |
| 16 | 12000 | 435.5 | 3264.7 | 32.78 |
| 16 | 16000 | 350.96 | 4321.12 | 40.73 |
| 16 | 32000 | 191.82 | 9519.83 | 73.77 |
| 16 | 64000 | 89.89 | 70315.57 | 107.86 |
| 16 | 128000 | 37.14 | 320341.89 | 106.87 |
| 32 | 1000 | 1463.23 | 484.69 | 20.45 |
| 32 | 3000 | 1056.48 | 1390.94 | 27.97 |
| 32 | 8000 | 672.08 | 3467.44 | 43.31 |
| 32 | 12000 | 493.64 | 5421.31 | 58.54 |
| 32 | 16000 | 389.98 | 7153.23 | 74.18 |
| 32 | 32000 | 193.47 | 60545.88 | 104.15 |
| 32 | 64000 | 90.14 | 241085.44 | 109.03 |
| 32 | 128000 | 37.2 | 729767.39 | 107.93 |
| 64 | 1000 | 1985.41 | 1111.89 | 28.95 |
| 64 | 3000 | 1308.97 | 3831.83 | 42.42 |
| 64 | 8000 | 742.51 | 10256.26 | 73.71 |
| 64 | 12000 | 479.55 | 25856.29 | 105.22 |
| 64 | 16000 | 366.7 | 64582.75 | 106.38 |
| 64 | 32000 | 193.96 | 210029.04 | 103.56 |
| 64 | 64000 | 90.04 | 551046.67 | 109.11 |
| 64 | 128000 | 37.23 | 1460910.97 | 107.16 |
| 128 | 1000 | 1862.57 | 3313.17 | 58.34 |
| 128 | 3000 | 1229.9 | 12804.29 | 83.19 |
| 128 | 8000 | 599.99 | 76951.83 | 120.31 |
| 128 | 12000 | 490.97 | 132923.66 | 102.77 |
| 128 | 16000 | 366.9 | 202028.47 | 106.27 |
| 128 | 32000 | 193.99 | 447155.56 | 103.37 |
| 128 | 64000 | 90.24 | 1030905.76 | 108.82 |
| 128 | 128000 | 37.26 | 2588323.31 | 107.9 |
| 256 | 1000 | 2721.29 | 10745.39 | 61.43 |
| 256 | 3000 | 1312.41 | 49469.44 | 115.03 |
| 256 | 8000 | 586.61 | 191868.01 | 124.1 |
| 256 | 12000 | 480.7 | 253298.04 | 104.74 |
| 256 | 16000 | 372.47 | 335081.82 | 104.25 |
| 256 | 32000 | 194.16 | 662740.63 | 103.3 |
| 256 | 64000 | 90.07 | 1452253.46 | 109.01 |
| 256 | 128000 | 37.26 | 3529105.43 | 107.16 |

The 2721.29 output tok/s point is decimal 1000/1024/C256 on August 29, not a
throughput claim for all input lengths or another client/server configuration.
The separate August 28 retry covers 19 points and omits failed input 16000/C64;
that point has its own successful `zmqfix_retest_input16000_output1024_conc64.log`.

## September 8 full binary-context scan

All 16 main-scan points and both initial 256K points are below. Random inputs,
range ratio 1, seed 0, ignore EOS, offered rate infinity, one warmup, and the
OpenAI-compatible `/v1/completions` API are recorded in companion logs. The
`backend=vllm` client setting does not identify the native ATOM server as vLLM.
The requested output 512/C4 case is a separate contract from output 1024 points.

| Input | Target output | C | Completed / requested | Output tok/s | Mean TTFT ms | Mean TPOT ms | MTP acceptance % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 512 | 4 | 20 / 20 | 257.28 | 1642.66 | 11.94 | 72.22 |
| 8192 | 1024 | 8 | 40 / 40 | 442.11 | 2145.34 | 15.23 | 69.94 |
| 8192 | 1024 | 16 | 80 / 80 | 548.55 | 2960.20 | 25.02 | 70.68 |
| 8192 | 1024 | 32 | 80 / 80 | 638.40 | 7975.01 | 39.32 | 71.40 |
| 8192 | 1024 | 64 | 80 / 80 | 677.49 | 27189.87 | 56.20 | 71.88 |
| 8192 | 1024 | 128 | 128 / 128 | 601.29 | 82102.90 | 101.73 | 72.18 |
| 16384 | 1024 | 16 | 80 / 80 | 346.11 | 5858.29 | 39.84 | 67.68 |
| 16384 | 1024 | 32 | 80 / 80 | 374.39 | 16038.09 | 66.39 | 68.72 |
| 16384 | 1024 | 64 | 80 / 80 | 364.26 | 72792.42 | 85.94 | 69.56 |
| 32768 | 1024 | 16 | 80 / 80 | 189.60 | 13981.09 | 69.81 | 62.77 |
| 32768 | 1024 | 32 | 80 / 80 | 186.94 | 71272.80 | 93.57 | 64.63 |
| 32768 | 1024 | 64 | 80 / 80 | 188.04 | 182569.36 | 91.27 | 66.42 |
| 65536 | 1024 | 8 | 40 / 40 | 87.45 | 22646.21 | 68.76 | 59.99 |
| 65536 | 1024 | 16 | 80 / 80 | 85.55 | 85523.34 | 99.41 | 58.30 |
| 131072 | 1024 | 8 | 40 / 40 | 36.26 | 115774.07 | 102.88 | 54.97 |
| 131072 | 1024 | 16 | 80 / 80 | 36.05 | 319827.50 | 107.87 | 51.52 |
| 262144 | 1024 | 8 | 40 / 40 | 5.11 | 1476542.89 | 82.93 | 43.30 |
| 262144 | 1024 | 16 | 80 / 80 | 12.27 | 1127432.74 | 85.04 | 44.45 |

Two later 256K/C16 repeats failed with no final metrics, and another September 21
256K run stopped at progress 1/16. The initial 12.27 tok/s result is therefore not
stable production evidence. The main 16 points completed 1148/1148 requests;
the initial 256K points completed 120/120. Full-precision metrics, medians,
standard deviations, p99 values and actual token totals are in the archived JSONs.

For 8192/1024, C32 measured 638.40 tok/s with mean TTFT 7.98 s versus C64
677.49 tok/s with mean TTFT 27.19 s. This is a workload tradeoff, not a universal
concurrency recommendation. No production SLO was supplied or qualified.

## Final-image validation and other unified iterations

The exact comparison uses 8192 input, 1024 target output, C8, 40 requests, one
warmup, seed 0, and ignore EOS. Final-image logs are named `mm-mtp-candidate`, while
`final-exact*` names refer to the preceding iteration. Names alone are not a
reliable final-version indicator.

| Iteration | Completed | Output tok/s | Mean TTFT ms | Mean TPOT ms |
| --- | ---: | ---: | ---: | ---: |
| Previous unified 1 | 40/40 | 432.61 | 2175.00 | 15.45 |
| Previous unified 2 | 40/40 | 450.56 | 1969.53 | 15.42 |
| Previous unified 3 | 40/40 | 437.19 | 2057.76 | 15.37 |
| Final image 1 | 40/40 | 429.23 | 2014.10 | 15.37 |
| Final image 2 | 40/40 | 452.62 | 2045.55 | 15.16 |
| Older paired container | 40/40 | 445.42 | 1892.17 | 15.77 |
| Earlier unified iteration | 40/40 | 454.32 | 1967.73 | 15.07 |

The previous three-run mean 440.12 and final two-run mean 440.925 differ by less
than the measured spread. Do not describe this as an established speedup.
A separate input 8000/N80/40-warmup unified run measured 455.96 tok/s and is
kept separately in the all-records CSV and raw logs.

The [final-image smoke](raw/unified-validation/glm52-mm-mtp-candidate-smoke.json)
returned `GLM52 OK`. The corresponding MTP snapshot reports 117 drafts and 76
accepted tokens, with MTP enabled. Functional output and MTP activity do not
establish numerical equivalence or full quality acceptance.

## Real long-context attempts

| Actual input / target output | Recorded result | Interpretation |
| --- | --- | --- |
| 524288 / 8 | 1/1; mean TTFT 245382.30 ms; mean TPOT 26.99 ms | Successful bounded completion, not semantic retrieval validation |
| 1048576 / 8 | 0/1; no valid latency | Input equals configured limit before output is added; definitive server rejection cause absent |
| 1048575 / 1 probe | Incomplete log without result summary | No pass established |
| Files under `glm52_1m_verify` | Three input 8000/C1 runs; 30/30 | Small-input tests under a 1M-capacity configuration; do not label them 1M-input tests |

Full logs and probe source are in `raw/long-context/`. The historical higher-memory
server log `raw/atom-results/glm52-1m-server.log` uses .92 memory utilization and
32 maximum sequences; it must not be substituted for the .83/512 baseline.

## September 21 comparison limits

The archived [comparison CSV](raw/september-reproduction/summary_vs_baseline0828.csv)
compares decimal 8000/C1/N10 and decimal 8000/C64/N640 to the older results-root
baseline. Its C64 baseline uses N256. The reported +1.5% throughput therefore
is not a controlled repeat with identical request counts. Other generic JSONs
record observed 8192 or 32768 inputs under a different contract. Unknown requested
lengths remain blank rather than being inferred from those observed values.

## Rebuild the all-records CSV

From this recipe directory:

```bash
python3 scripts/summarize_results.py
```

The script runs on the CPU, checks every archived source hash and byte count,
and reads individually identifiable benchmark logs/JSONs plus failed-repeat
stubs. Multi-result aggregate logs and summary mirrors remain raw evidence, not
new rows. The canonical CSV is a curated subset of the same source records.

`acceptance_rate_unit` distinguishes log percentages from JSON fractions.
Missing metrics remain blank, p95 is not invented, and `failed` is explicitly
`num_prompts - successful` when both counts exist. Failed-record zeros remain
source data, not usable latency measurements. No script imports a GPU library,
launches a service, or issues an inference request.

## Remaining gaps

Protected originals under `/home/xulin/glm5-test` and the image archive were
inaccessible. Some failed-repeat raw JSONs and historical launch scripts could
not be recovered. Original weights are not hash-pinned. No new long-duration
stability, quality, accuracy, power, production SLO, or actual1M success was
established on node3. Other-host October PD evidence is excluded from this matrix.

[Back to recipe](../README.md)
