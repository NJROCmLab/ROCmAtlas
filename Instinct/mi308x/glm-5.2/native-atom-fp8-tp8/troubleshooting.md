# Troubleshooting and Evidence Limits

## Revision-label conflict

The retained native image labels ATOM as
`b6b5a224d3b863ac1a50a8b117b7b75c092b120c`. The combined-image Dockerfile
instead labels its copied GLM-5.2 tree as
`b6b5a2242d941672cc0b23f4b03222a6f8a6d4bc+local-patches`.
No checked source-tree HEAD or complete patch-content reconstruction resolved
this conflict during ingestion. Retain both labels as provenance; use the
recorded image IDs to identify actual retained images. Do not claim a clean
source build from either label alone.

## Missing MoE kernel / unsupported block_m

The archived pinned-runtime, AITER-only, and dual-runtime failure logs report a
missing CK stage-2 FP8 MoE kernel followed by
`Unsupported block_m value for moe heuristic dispatch: 16` and engine shutdown.
The retained successful image keeps the complete GLM-5.2 Python/ATOM/AITER
environment together. Replacing only one dependency did not establish a working
combination. Downstream TCPStore/RCCL teardown errors are not enough to diagnose
the initial failure as a communication fault.

All three full failure logs are in `results/raw/unified-validation/`. Their
precise per-attempt dependency manifests were not recovered, so filename-to-build
attribution remains limited.

## Model context limit versus usable KV capacity

Baseline model length resolves to 1,048,576, while an examined baseline startup
shows about 44,400–45,138 blocks per rank with block size 16. Configured model
length alone does not establish that a 1M prompt fits.

The archived `deploy_glm52_256k.sh` is an identity/container variant of the old
baseline, not a command enforcing a 262,144-token context cap. The later
`deploy_glm52_1M.sh` and `start-glm52-1m.sh` raise memory utilization to 0.92
and lower maximum sequences to 32, but no matching successful actual 1M-input
test was established for these exact candidate scripts.

A baseline 524,288-input/8-output request succeeded. The
1,048,576-input/8-output case failed 0/1; its input already equals the configured
limit before output is added. The benchmark does not preserve a definitive
server rejection reason, so do not label this failure as proven OOM. Its zero
latencies mean no completed request, not instantaneous service.

## 256K instability

Two initial 262,144-input/1024-target-output cases completed, but subsequent C16
repeats failed without valid metrics. Another September 21 256K run has only an
incomplete progress log. Do not present the initial best throughput as stable
production capacity. The full result table preserves these negative outcomes.

## Original wrapper behavior

- `--check` is not guaranteed read-only: shared preflight can start a stopped
  container before the check branch.
- Peer detection uses the current wrapper PID path when probing the peer, which
  can miss another variant's server.
- Effective-config verification checks only some settings and can reuse a
  healthy old configuration without applying the candidate arguments.
- Existing-container mount validation checks paths but not read-only flags or
  the complete environment and security settings.
- `start-glm52-1m.sh` stops the existing server, and the standalone vLLM candidate
  removes its named container. They were not executed during ingestion.

These are static code findings about the preserved scripts, not newly reproduced
runtime failures. Use the explicit documented configuration and verify its
effective settings when performing a separately authorized reproduction.

## Completeness and quality gaps

Protected originals under `/home/xulin/glm5-test` were inaccessible; a bounded
noninteractive sudo read also required a password. The failed September 8 256K
repeat JSONs could not be recovered. Some historical launch scripts and the
15.56 GB image archive also have restricted read access.

Model config/tokenizer hashes were collected from the current model directory;
they do not prove all historical weight shards were identical. Historical
driver/package fingerprints, complete patched source rebuild inputs, production
SLO acceptance, and a comprehensive quality benchmark are not established by
this archive. Functional smoke and successful completion are narrower evidence.
