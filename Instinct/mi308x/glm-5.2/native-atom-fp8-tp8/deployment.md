# Deployment and Environment

## Retained images

| Role | Local tag | Docker image ID |
| --- | --- | --- |
| Native baseline | `glm52-atom:mi308x-patched-20260828` | `sha256:de9a940f420adfaa2dd061fcd05423d64377232d09f664565f237349a8369175` |
| Later combined image, GLM-5.2 runtime preserved separately | `glm5-atom-unified:20260909` | `sha256:4ed5aa122b2e4515f80d919ac6bc3ec17c7e83860e24498a9757a4032c072297` |

Both image IDs were found by read-only inspection on 2026-11-12. Neither had a
repository digest. These are **local tags and image IDs**, not publicly pullable
registry references or registry manifest digests.

The native image labels name base
`rocm/atom-dev:ubuntu24.04_py3.12_pytorch_release_2.10.0_glm52_agentic_0813`
and base digest
`sha256:067bf5bc67f138c526e24de93333c79c8d56dbee9a865d247959e6195f57948f`.
Its ATOM revision label is `b6b5a224d3b863ac1a50a8b117b7b75c092b120c`,
with local patch labels. AITER is labeled
`2a7c1b1de1709f37bb962a9bea7b4649b4accfae`.
The unified Dockerfile gives a conflicting GLM-5.2 ATOM revision label. See
[limitations](troubleshooting.md); image identity is established more firmly
than a clean source-rebuild identity.

The unified image copies the complete GLM-5.2 ATOM, AITER, and Python trees to
`/opt/ATOM-glm52`, `/opt/aiter-glm52`, and `/opt/venv-glm52`. Its recorded
Transformers version is 5.12.1. The generic unified source label
`a2c368c587a94dd093c5260e6cda44d3761c292f` describes a different retained tree;
it must not be presented as the GLM-5.2 serving revision.

Exact historical host driver/kernel and every runtime package version were not
recovered for each campaign. Do not substitute the current host fingerprint
for those historical fields. See the allowlisted
[current image/device inspection](configs/inspection-2026-11-12/host-and-images.json).

## Model and storage

The historical model mount is `/volumes/oss2/models:/data/models`, with model
`/data/models/GLM-5.2-FP8`. Use a read-only model mount when recreating it.
The current config identifies `GlmMoeDsaForCausalLM`, `glm_moe_dsa`, BF16 dtype,
FP8 E4M3 weights, dynamic activation scheme, and 128 x 128 weight blocks.
Original model revision and full weight-shard hashes are not available.

Metadata captured on 2026-11-12 is in [configs](configs/inspection-2026-11-12/host-and-images.json).
The current model config SHA256 is
`d1539d36be7546a1d827fe9cf74c55874695652efb6a5aaa3e60cde1c76ba819`.
The safetensors index hash is recorded as metadata, not a checksum of the tensors.

A historical native image archive exists at
`/volumes/oss2/glm5-atom-results/glm52-atom-mi308x-patched-20260828.tar`
(15,560,876,032 bytes). Its contents were permission denied during ingestion,
so its checksum and archive-to-image correspondence were not verified. The
archive and model weights are not stored in Git. On another host, obtain the
correct image artifact first, import it with `docker load --input <archive>`,
and verify its resulting image ID before using this recipe.

## Launch the retained native baseline

The following command is a documented reconstruction of the archived baseline
arguments, using read-only model storage and a new container name. It was not
executed during ingestion. It needs an available set of eight GPUs and a free
host port; it does not stop another service.

Run from a host shell after provisioning the retained native image:

```bash
model_root=/volumes/oss2/models
result_root=/volumes/oss2/glm52-reproduction
mkdir -p "$result_root/atom-home-node3"

docker image inspect glm52-atom:mi308x-patched-20260828 --format '{{.Id}}'
# Verify sha256:de9a940f420adfaa2dd061fcd05423d64377232d09f664565f237349a8369175.

docker run -d --name glm52-native-reproduction \
  --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add CAP_SYS_ADMIN --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --ulimit nofile=65536:524288 --shm-size=128G \
  -e HOME=/data/results/atom-home-node3 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e GPU_ARCHS=gfx942 \
  -e PYTHONPATH=/app/ATOM -e ATOM_PROFILER_MORE=0 \
  -e AITER_BYPASS_TUNE_CONFIG=1 -e AITER_LOG_LEVEL=WARNING \
  -e AITER_QUICK_REDUCE_QUANTIZATION=INT4 \
  -e AITER_USE_FLYDSL_MOE_SORTING=1 \
  -v "$model_root:/data/models:ro" -v "$result_root:/data/results" \
  -w /app/ATOM \
  glm52-atom:mi308x-patched-20260828 \
  /opt/venv/bin/python -u -m atom.entrypoints.openai_server \
  --model /data/models/GLM-5.2-FP8 --served-model-name GLM-5.2-FP8 \
  --host 0.0.0.0 --server-port 8000 --trust-remote-code \
  --tensor-parallel-size 8 --kv_cache_dtype fp8 --block-size 16 \
  --max-num-seqs 512 --gpu-memory-utilization 0.83 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32,64]' \
  --no-enable_prefix_caching \
  --online_quant_config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}' \
  --num-speculative-tokens 3 --method mtp
```

The archived wrapper additionally used privileged-container settings and checked
PTL state. The reconstructed command's exact container security settings have
not been retested; this is not a claim of a newly validated launch wrapper.
Do not change host power or PTL settings based solely on archived script comments.

The final unified-image alternative is the archived
[start.sh](docker/historical-unified/start.sh) `glm52` branch. It uses the
preserved `/opt/venv-glm52/bin/python` and model-specific PYTHONPATH. That
script also contains another model branch because it is an unchanged historical
build artifact. Only the GLM-5.2 branch belongs to this recipe's test claims.

## Readiness and functional validation

Watch container startup logs for model loading, effective engine arguments,
per-rank KV pool size, and server readiness. Inspect the actual prefix-cache,
precision, MTP, and memory settings before calling the service validated.

After launching your own reproduction, check its endpoint:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.2-FP8","messages":[{"role":"user","content":"Reply with exactly GLM52 OK."}],"max_tokens":256,"temperature":0,"stream":false}'
```

Historical final-image smoke evidence returned `GLM52 OK`. These commands
demonstrate functional checks, not numerical equivalence or a comprehensive
quality benchmark. No such new checks were sent during ingestion.

## Benchmark contract

To reproduce the final-image comparison, run the benchmark from a shell inside
the correctly configured GLM-5.2 image environment. This issues GPU requests:

```bash
python -m atom.benchmarks.benchmark_serving \
  --model GLM-5.2-FP8 --backend vllm \
  --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
  --tokenizer /data/models/GLM-5.2-FP8 --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
  --num-prompts 40 --num-warmups 1 --max-concurrency 8 \
  --request-rate inf --ignore-eos --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el
```

`--backend vllm` selects the client's API backend; it does not establish that
the server is vLLM. These native ATOM tests used an OpenAI-compatible endpoint.
Use separate output directories for new measurements and retain the actual
generated token count; target 1024 does not imply every artifact totals exactly
`1024 * requests` tokens. The historical client exposes p99 here, not p95.

## Historical scripts and rebuild limits

[scripts/historical](scripts/historical/deploy_glm52.sh) preserves three original
deployment wrappers and two later 1M candidates. They are not all validated
alternatives. See [troubleshooting](troubleshooting.md) before using them.

[docker/historical-unified](docker/historical-unified/Dockerfile) preserves the
original combined-image Dockerfile and scripts as build provenance. Rebuilding
requires retained local base images and mixed-model source archives that are not
included here. This directory is not a self-contained clean-source rebuild.
Local patch labels and selected source snapshots do not replace those inputs.

Stop and remove only your own reproduction container when finished:

```bash
docker stop glm52-native-reproduction
docker rm glm52-native-reproduction
```
