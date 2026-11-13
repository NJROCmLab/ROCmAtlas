# GLM-5.2-FP8 — Native ATOM on MI308X

Deployment instructions and selected benchmark results from node3, using
8 x AMD Instinct MI308X and tensor parallel size 8. Results are historical;
this guide uses the published August 28 image. The later unified-image checks
in the CSV remain separately identified. No new inference was run during this update.

## Environment

| Item | Configuration |
| --- | --- |
| Deployment image on Docker Hub | `docker.io/cubeforge/rocm_atom:gfx942-atom-glm52-20260828` |
| Registry manifest digest | `sha256:8ca419b3c175521bf245ef0168cab5282b543a4c735c14c0ab2fe4a46ce93370` |
| Deployment image ID | `sha256:de9a940f420adfaa2dd061fcd05423d64377232d09f664565f237349a8369175` |
| Later historical validation image | `glm5-atom-unified:20260909`, ID `sha256:4ed5aa122b2e4515f80d919ac6bc3ec17c7e83860e24498a9757a4032c072297` |
| Model | `/data/models/GLM-5.2-FP8`, `GlmMoeDsaForCausalLM` / `glm_moe_dsa` |
| Precision | FP8 E4M3 checkpoint, BF16 model dtype, FP8 KV/index cache |
| Published-image runtime | `/app/ATOM`, `/opt/venv/bin/python`; use the dependencies bundled in this image |
| Serving | TP8, MTP3, block size 16, prefix cache disabled |
| Memory / scheduling | GPU memory utilization 0.83, maximum sequences 512 |

## Pull the deployment image

The image is available from [Docker Hub](https://hub.docker.com/r/cubeforge/rocm_atom/tags?name=gfx942-atom-glm52-20260828).
Run in Bash and keep `GLM52_IMAGE` set for the launch command below:

```bash
export GLM52_IMAGE='docker.io/cubeforge/rocm_atom:gfx942-atom-glm52-20260828'
docker pull "$GLM52_IMAGE"
docker image inspect "$GLM52_IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
```

The expected image ID and registry manifest digest are listed above; they are
separate identities. For an immutable pull, use:

```bash
export GLM52_IMAGE='docker.io/cubeforge/rocm_atom@sha256:8ca419b3c175521bf245ef0168cab5282b543a4c735c14c0ab2fe4a46ce93370'
docker pull "$GLM52_IMAGE"
```

This published image is the August 28 artifact originally tagged locally as
`glm52-atom:mi308x-patched-20260828`. Its runtime is `/app/ATOM` with
`/opt/venv/bin/python`. The later unified image uses different runtime paths and
has a different image ID; its two September validation rows do not validate the
Docker Hub image. Source revision labels between those historical images
conflict, so a clean-source rebuild is not established. Exact historical host
kernel/driver and complete dependency versions were not recovered for every run.

## Start the service

Prepare the model directory, an unused set of eight GPUs, and a free port 8000.
Run from the same host shell after pulling the image. This command follows the
August-image launch script with a new container name. Runtime paths and argument
names were checked against that image; serving was not rerun during this update.

```bash
model_root=/volumes/oss2/models
result_root=/volumes/oss2/glm52-serving
mkdir -p "$result_root/atom-home-node3"

docker image inspect "$GLM52_IMAGE" --format '{{.Id}}'

docker run -d --name glm52-native \
  --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add CAP_SYS_ADMIN --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt label=disable \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --ulimit nofile=65536:524288 \
  -e HOME=/data/results/atom-home-node3 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e GPU_ARCHS=gfx942 \
  -e PATH=/opt/venv/bin:/root/.cargo/bin:/usr/local/go/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e PYTHONPATH=/app/ATOM \
  -e ATOM_PROFILER_MORE=0 -e AITER_BYPASS_TUNE_CONFIG=1 \
  -e AITER_LOG_LEVEL=WARNING -e AITER_QUICK_REDUCE_QUANTIZATION=INT4 \
  -e AITER_USE_FLYDSL_MOE_SORTING=1 \
  -v "$model_root:/data/models:ro" -v "$result_root:/data/results" \
  -w /app/ATOM "$GLM52_IMAGE" \
  /opt/venv/bin/python -m atom.entrypoints.openai_server \
  --model /data/models/GLM-5.2-FP8 --served-model-name GLM-5.2-FP8 \
  --host 0.0.0.0 --server-port 8000 --trust-remote-code \
  --tensor-parallel-size 8 --kv_cache_dtype fp8 --block-size 16 \
  --max-num-seqs 512 --gpu-memory-utilization 0.83 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32,64]' \
  --no-enable_prefix_caching \
  --online_quant_config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}' \
  --num-speculative-tokens 3 --method mtp
```

`AITER_QUICK_REDUCE_QUANTIZATION=INT4` is a communication setting, not INT4
model weights. Do not replace these native ATOM arguments with vLLM flags.

## Verify and benchmark

Watch `docker logs -f glm52-native` for readiness, effective cache/precision
settings, MTP initialization, and per-rank KV capacity. Then check the endpoint:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.2-FP8","messages":[{"role":"user","content":"Reply with exactly GLM52 OK."}],"max_tokens":256,"temperature":0,"stream":false}'
```

The later unified image historically returned `GLM52 OK` with MTP enabled.
Check the pulled image independently. The following benchmark uses the same
8192/1024, C8 workload as the later validation, in the published image's runtime;
record a new result rather than assigning the later image's throughput to it:

```bash
docker exec glm52-native /opt/venv/bin/python \
  -m atom.benchmarks.benchmark_serving \
  --model GLM-5.2-FP8 --backend vllm \
  --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
  --tokenizer /data/models/GLM-5.2-FP8 --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
  --num-prompts 40 --num-warmups 1 --max-concurrency 8 \
  --request-rate inf --ignore-eos --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el
```

The client's `backend=vllm` selects the API protocol; the server is native ATOM.
Stop only your own container when finished: `docker stop glm52-native` followed
by `docker rm glm52-native`.

## Results

[native-atom-results.csv](native-atom-results.csv) contains two separately labeled
result sets. Latencies are milliseconds; throughput is tokens/s. Total throughput
includes prompt tokens. Target output length does not replace actual measured
output-token totals. The `configuration` column distinguishes the baseline from
the later unified-image checks. Measurement dates and image identities are
documented here rather than repeated in the CSV.

- `baseline`: 56 completed points selected from the final
  published baseline summary. The C1/8/16/32 rows come from August 27 and the
  C64/128/256 rows from August 29. Input lengths are decimal 1000–128000, with
  target output 1024. Per-run image IDs were not established.
- `unified-image-check`: two September 9 runs on the retained final image,
  8192/1024, C8, 40/40 requests each, one warmup. Output throughput was 429.23 and
  452.62 tok/s; mean 440.925. These are the final image checks, not a complete
  final-image concurrency sweep.

The per-run baseline IDs are unknown, so the matrix is not an exact-image
acceptance test for the published Docker Hub artifact. The baseline matrix is
not attributed to the later final image. Do not combine
the two result sets into a single performance claim. Missing p95 or other values
are not invented.

## Limits and source references

The configured model limit resolves to 1,048,576, but this does not establish
1M-input capacity. The examined native baseline passed 524288 input / 8 output;
1048576 input / 8 output failed 0/1. Initial 256K cases were followed by failed
repeats. Stable 256K/1M serving and comprehensive quality acceptance are not
established by these CSVs. Other-host Mooncake/PD results are outside this guide.

The model config SHA256 observed on November 12 was
`d1539d36be7546a1d827fe9cf74c55874695652efb6a5aaa3e60cde1c76ba819`;
this does not pin every weight shard. The baseline summary source is
`/volumes/oss2/models/benchmark_summary_glm52_atom_0828.csv` (SHA256
`aca76db6ac1af95e096946641964f603cf732231f945775e718f0f41debe6d04`).
Final-image checks came from the two `glm52-mm-mtp-candidate-exact*` benchmark
logs in `/home/hxh/glm5-atom-unified/validation/`. The August-image command source is `/home/hxh/work/glm_scripts/deploy_glm52.sh`;
its runtime paths and CLI spellings were checked against the published image's
`atom/model_engine/arg_utils.py` and `atom/benchmarks/benchmark_serving.py`.
Original machine artifacts remain outside the repository.

[Back to MI308X](../README.md)
