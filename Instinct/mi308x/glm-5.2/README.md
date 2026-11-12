# GLM-5.2-FP8 on MI308X

Historical deployment and test evidence collected on **node3**, using
**8 x AMD Instinct MI308X**, tensor parallel size 8. Repository ingestion and
read-only metadata inspection took place on **2026-11-12**; no inference,
benchmark, service restart, or GPU stress test was run during ingestion.

## Deployment methods

| Method | Evidence | Guide |
| --- | --- | --- |
| Native ATOM | August/September scans, retained image validation, long-context attempts, and rejected configurations | [Native ATOM FP8 TP8](native-atom-fp8-tp8/README.md) |
| vLLM with ATOM plugin | Earlier July/August deployment, serving results, and optimization records | [vLLM + ATOM FP8 TP8](vllm-atom-fp8-tp8/README.md) |

These are separate serving stacks and benchmark contracts. Do not compare their
headline throughput without matching input/output lengths, client version,
sampling, request rate, warmup, concurrency, and server configuration.

## Evidence boundaries

- Results are historical, with raw artifacts and provenance in each recipe.
- The local model directory identifies `GlmMoeDsaForCausalLM` / `glm_moe_dsa`,
  FP8 E4M3 block128 weights with BF16 model dtype. Metadata hashes do not pin all
  checkpoint tensors or establish an immutable upstream revision.
- Current read-only device identification found eight `AMD Instinct MI308X OAM`
  devices with PCI ID `1002:74a2`. This is an inspection, not historical hardware
  acceptance or a current performance measurement.
- A configured 1,048,576-token model limit is not proof of a successful 1M-input
  deployment. See the native recipe's actual long-context outcomes.
- Some protected original files cannot be read with the current account. Each
  recipe lists its gaps; this upload contains the recoverable evidence rather
  than claiming every historical artifact is available.

## Other-host records found on node3

A copied October 9 report describes vLLM/Mooncake tests on **node1 and node2**,
including a 1,047,000-input/1-output PD completion. It is not node3 evidence and
its original CSVs and deployment scripts were not inspected in this ingestion.
It is therefore excluded from the two recipe result matrices. Its source is
`/home/hxh/glm53_flash_1m_verify_20261103/GLM52_1M_PD_20261009.md`.
A separate October 19 retrieval artifact in the same directory timed out with
zero completed cases; it does not establish successful long-context correctness.

[Back to Instinct](../../README.md)
