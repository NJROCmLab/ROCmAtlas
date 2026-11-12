# GLM-5.2 Ingestion Implementation Plan

> **For agentic workers:** Execute the documentation and CPU-only verification tasks below; independent historical evidence audits may run in parallel.

**Goal:** Publish the first source-backed model deployment and complete recoverable result archive.

**Architecture:** Separate native ATOM and vLLM + ATOM plugin recipes inside
`Instinct/mi308x/glm-5.2/`, with raw artifacts, source manifests and English guides.

**Tech Stack:** Markdown, Python standard library, Git; no GPU execution.

**Spec:** [Ingestion design](../specs/2026-11-12-glm52-ingestion-design.md)

## Global Constraints

- English authored documentation; unchanged source evidence retains original bytes and language.
- No new inference, endpoint request, deployment, service changes or GPU tests.
- Preserve exact hardware/model/precision/engine/scenario and historical evidence boundaries.
- Retain failures and partial suites; list access and reproducibility gaps.

## Review Focus

- Same-name CSVs describe different August campaigns.
- Native ATOM and vLLM plugin results use different contracts.
- Model context limit and filenames do not prove actual 1M input success.
- Original-image and unified-image ATOM labels conflict.
- JSON/log mirrors are evidence records, not independent runs.

## Tasks

- [x] Audit independent historical evidence sources and cross-check summaries against raw metrics.
- [x] Archive selected source files with hashes and write deployment/results/limitation guides.
- [x] Add model/hardware navigation and update the root and Instinct indexes.
- [x] Verify every archived source hash, links, benchmark coverage, negative cases and CPU-only normalizer behavior.
- [ ] Review the complete change, commit, push and verify the remote tree.
