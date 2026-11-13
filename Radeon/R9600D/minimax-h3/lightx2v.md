# MiniMax-H3 on R9600D with LightX2V

Deploy the `fl2av` first/last-frame audio-video pipeline on **8 × Radeon AI PRO
R9600D (gfx1201, 32 GB per GPU)** with **TP4 × SP2**, 1344 × 768 output,
124 frames at 24 fps and four denoising steps.

**Validation status:** the manual deployment procedure below has not been tested
end-to-end on a fresh host. The [result CSV](lightx2v-results.csv) contains two
formal requests from the archived October 24, 2026 campaign, using a different
image from the November deployment image. This documentation sync performed
static checks only.

## Environment and artifacts

| Item | Recorded value |
| --- | --- |
| Historical host | Ubuntu 24.04.4 LTS; kernel `6.17.0-42-generic`; AMD EPYC 9335 |
| Historical driver | amdgpu `7.1.9.31600000` |
| Historical runtime | PyTorch `2.11.0+gitd0c8b1f`; HIP `7.2.53211` |
| LightX2V upstream revision | `cc9429192971815afff8368f74bd10adcc6fed48`, with deployment-specific changes in the supplied image/package |
| Precision | Dense BF16 DiT; VAE bulk FP16 with sensitive layers FP32; not an entirely BF16 pipeline |
| Model | MiniMax-H3 plus `minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors` |
| Deployment package | `minimax-h3-v3-20261024T174500Z.zip` (12,902,114,675 bytes) |
| Historical test image ID | `sha256:74224be7ca2a78801febb40a90f867b791fd2e12c9b1ff1a2079a3786a81ee82` |
| November deployment image ID | `sha256:c216801fe387bc8528ef6702fdc7c6d905565a560068d4111d7d6fc9af71e95e` (local image metadata checked during the documentation review) |

Obtain the deployment package, model directory and LoRA weights separately; they
are not hosted in this repository and no public package download is supplied.
The package contains the configuration, input images/prompt and asset manifests.
A bare upstream LightX2V checkout does not contain all the packaged changes.
The model revision is not recorded as a public revision ID; use the package's
per-file SHA-256 manifests to identify the exact model and LoRA bytes.

Use a host with Docker, working ROCm device access, eight available R9600D GPUs,
`unzip`, Python 3.11+ (for `hashlib.file_digest` in the asset checker), and
`ffprobe`. Build a fresh device/NUMA map on the target host. The machine storing
the archive is not evidence of the target hardware.

## Pull the deployment image

**Docker Hub image: pending confirmation.** The source guide supplies only the
Alibaba Cloud reference below. This is retained as the source registry procedure;
a Docker Hub pull command is not yet available in this guide.

Authenticate to the source registry if required, then pull:

```bash
export H3_IMAGE='crpi-f1u1q4ng6g4sjo5l.cn-hangzhou.personal.cr.aliyuncs.com/cube_rocm/radeon:gfx1201-minimax-h3-lightx2v-20261112-1701'
docker pull "$H3_IMAGE"
docker image inspect "$H3_IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
```

The ID above identifies the locally inspected November image; an immutable remote
manifest digest was not independently verified in this review. Record the pulled
image ID and registry digest when reproducing. Do not assign the October timings
to this November image without measuring it.

## Prepare assets

Run the following in Bash, replacing the host paths. Keep the exported variables
in the same shell for subsequent steps.

```bash
set -euo pipefail
export H3_PACKAGE='/path/to/minimax-h3-v3-20261024T174500Z.zip'
export H3_PARENT='/path/to/h3-deployment'
export H3_MODEL_DIR='/path/to/MiniMax-H3'
export H3_WEIGHTS_DIR='/path/to/weights'
mkdir -p "$H3_PARENT"
unzip -q "$H3_PACKAGE" -d "$H3_PARENT"
export H3_BENCH="$H3_PARENT/minimax-h3-v3-20261024T174500Z"
test -d "$H3_MODEL_DIR"
test -f "$H3_WEIGHTS_DIR/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
test -f "$H3_BENCH/configs/1344x768-8gpu.json"
test -f "$H3_BENCH/inputs/first-frame.png"
test -f "$H3_BENCH/inputs/last-frame.png"
test -f "$H3_BENCH/inputs/prompt.txt"
mkdir -p "$H3_BENCH/output" "$H3_BENCH/cache/server/1344x768-8gpu"
cd "$H3_BENCH"
python3 scripts/verify_assets.py
```

The checker reads `H3_MODEL_DIR` and `H3_WEIGHTS_DIR`, checks all recorded
model/LoRA files, root model configurations and the three bundled inputs, then
writes an asset verification receipt inside the package. It reads large weight
files but does not launch inference. Use the package inputs for comparison with
the recorded benchmark; other inputs define a different workload.

The eight-GPU configuration must have SHA-256
`36de66e3ca775da57bdd3ba2eba7a176adafe6e1899589f8b76ee6a974f90bd1`:

```bash
printf '%s  %s\n' \
  '36de66e3ca775da57bdd3ba2eba7a176adafe6e1899589f8b76ee6a974f90bd1' \
  "$H3_BENCH/configs/1344x768-8gpu.json" | sha256sum -c -
```

Its contents are reproduced here for inspection; use the file supplied in the
package for the checksum check:

```json
{
  "infer_steps": 4,
  "num_frames": 124,
  "fps": 24,
  "enable_cfg": false,
  "cpu_offload": false,
  "offload_granularity": "model",
  "use_adaln_cache": true,
  "adaln_cache_dir": "/bench/cache/adaln",
  "text_encoder_cpu_offload": false,
  "vae_cpu_offload": true,
  "attn_type": "aiter_attn",
  "rms_type": "torch_native",
  "rope_type": "minimax_h3_triton_rope",
  "feature_caching": "NoCaching",
  "use_compile": false,
  "video_flow_shift": 6.0,
  "audio_flow_shift": 3.0,
  "h3_step_update": "training_euler",
  "vae_spatial_scale_factor": 16,
  "lora_dynamic_apply": false,
  "lora_configs": [
    {
      "path": "/weights/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
      "strength": 1.0,
      "alpha": 128
    }
  ],
  "warmup": false,
  "text_encoder_tensor_parallel": true,
  "vae_decode_parallel": true,
  "vae_encode_parallel": true,
  "vae_encoder_conv_mode": "torch_channels_last",
  "text_encoder_conditioning_cache": false,
  "condition_cache": false,
  "local_files_only": true,
  "size": [
    768,
    1344
  ],
  "parallel": {
    "tensor_p_size": 4,
    "seq_p_size": 2
  },
  "h3_stagger_tp8_reductions": false,
  "use_fused_qkv": false,
  "use_fused_qkv_norm_rope": true,
  "vae_sensitive_layer_dtype": "fp32",
  "h3_fused_indexed_adaln": true,
  "h3_allow_head_padding": false,
  "qkv_norm_rope_type": "triton-tiled",
  "h3_fused_swiglu": true,
  "h3_gpu_condition_transport": false,
  "h3_owned_video_postprocess": false
}
```

TP4 × SP2 uses all eight GPUs. DiT and text encoder remain resident; the VAE is
offloaded. The configuration enables tiled QK normalization/RoPE, fused indexed
AdaLN and SwiGLU, with `aiter_attn`. Keep `reuse=false`, `condition_cache=false`
and `text_encoder_conditioning_cache=false` for independent requests.

## Map devices and launch

Inspect the target host before selecting eight unique render nodes:

```bash
ls -l /dev/kfd /dev/dri/renderD*
lspci -nn | grep -Ei 'amd|display|vga'
numactl --hardware
ss -ltn | grep -E ':18092|:18093' || true
```

Confirm the product identity and PCI/NUMA placement of the selected GPUs. The
render numbers below are examples to replace with the target's map. Ports 18092
and 18093 must be free. Historical results used CPU/memory NUMA node 0; this
portable launch leaves CPU placement to the host, so it does not reproduce that
binding automatically.

```bash
H3_RENDER_DEVICES=(128 129 130 131 132 133 134 135)
[[ "${#H3_RENDER_DEVICES[@]}" -eq 8 ]]
[[ "$(printf '%s\n' "${H3_RENDER_DEVICES[@]}" | sort -u | wc -l)" -eq 8 ]]
H3_DEVICE_ARGS=()
for n in "${H3_RENDER_DEVICES[@]}"; do
  test -c "/dev/dri/renderD$n"
  H3_DEVICE_ARGS+=(--device "/dev/dri/renderD$n")
done

docker run -d --name minimax-h3-r9600d-8gpu \
  --restart=no --network host --ipc host \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  --device /dev/kfd "${H3_DEVICE_ARGS[@]}" \
  --group-add "$(stat -c '%g' /dev/kfd)" \
  --group-add "$(stat -c '%g' "/dev/dri/renderD${H3_RENDER_DEVICES[0]}")" \
  --mount "type=bind,src=$H3_BENCH,dst=/bench" \
  --mount "type=bind,src=$H3_MODEL_DIR,dst=/models/MiniMax-H3,readonly" \
  --mount "type=bind,src=$H3_WEIGHTS_DIR,dst=/weights,readonly" \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HSA_USE_SVM=1 -e NCCL_P2P_DISABLE=1 -e NCCL_PROTO=Simple \
  -e NUMPY_MADVISE_HUGEPAGE=0 -e OMP_NUM_THREADS=1 \
  -e PLATFORM=amd_rocm -e TZ=UTC \
  -e LIGHTX2V_CACHE_DIR=/bench/cache/server/1344x768-8gpu \
  --entrypoint torchrun "$H3_IMAGE" \
  --standalone --nproc_per_node=8 -m lightx2v.server \
  --model_cls minimax_h3 --model-variant fl2av \
  --model_path /models/MiniMax-H3 \
  --config_json /bench/configs/1344x768-8gpu.json \
  --host 127.0.0.1 --port 18092 --metric_port 18093
```

The explicit arguments override the image's default ports (18094/18095). Keep
`HSA_USE_SVM=1`, `NCCL_P2P_DISABLE=1`, `NCCL_PROTO=Simple` and
`NUMPY_MADVISE_HUGEPAGE=0` for this eight-GPU recipe. The package also contains
other GPU-count configurations with different policies; they are outside this
guide's scope.

Check startup logs and wait for readiness before submitting a task:

```bash
docker logs --tail 100 minimax-h3-r9600d-8gpu
curl --noproxy '*' -fsS http://127.0.0.1:18092/health
```

Expected health response: `{"status":"ok"}`. A health response alone does not
validate generation or performance.

## Generate and validate an audio-video sample

This submits one asynchronous request using the bundled inputs. The URLs are
local to the target host, and the asset/output paths in the request are container
paths. The Python client bypasses proxy settings for the local service.

```bash
python3 - <<'PYTHON'
import json
import os
from pathlib import Path
import urllib.request

root = Path(os.environ['H3_BENCH'])
body = {
    'task_id': 'manual-fl2av-001',
    'task': 'fl2av',
    'prompt': (root / 'inputs/prompt.txt').read_text().strip(),
    'seed': 42,
    'image_path': '/bench/inputs/first-frame.png',
    'last_frame_path': '/bench/inputs/last-frame.png',
    'save_result_path': '/bench/output/manual-fl2av-001.mp4',
    'num_frames': 124,
    'size': [768, 1344],
    'reuse': False,
}
request = urllib.request.Request(
    'http://127.0.0.1:18092/v1/tasks/video/',
    data=json.dumps(body).encode(),
    headers={'Content-Type': 'application/json'},
)
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with client.open(request, timeout=60) as response:
    print(response.read().decode())
PYTHON
```

Use the `task_id` returned by the server, poll until the task succeeds, and inspect
the output. Do not run `ffprobe` while the file is still being generated.

```bash
export H3_TASK_ID='replace-with-returned-task-id'
curl --noproxy '*' -fsS "http://127.0.0.1:18092/v1/tasks/$H3_TASK_ID/status"
ffprobe -v error -show_streams -show_format "$H3_BENCH/output/manual-fl2av-001.mp4"
```

Check for 1344 × 768 video, 124 frames at 24 fps (about 5.167 seconds), and an
audio stream. Use new task IDs and output paths for subsequent requests. For a
benchmark, finish one warmup, then submit two independent formal requests
serially with the same inputs, seed, configuration and `reuse=false`. Record
server timing metrics and output validity for each; HTTP submission time is not
generation latency.

Stop this deployment when finished:

```bash
docker stop minimax-h3-r9600d-8gpu
```

## Historical final results

The CSV retains only the two formal requests for the final **1344 × 768,
8-GPU, TP4 × SP2** case from the October 24 archive. One warmup preceded them;
requests ran serially, unprofiled, seed 42, four steps, with no condition reuse.
The archive records both outputs as passing full media decode with video and
audio. These are archived outcomes, not checks rerun during this sync.

| Formal request | Pipeline time (s) | Server total cost (s) |
| --- | ---: | ---: |
| measured | 69.992584 | 69.998324 |
| repeated | 69.892370 | 69.896700 |

`pipeline_s` is the server's `RUN pipeline` timer; `total_cost_s` is its reported
total cost. Neither is client wall-clock latency. The original short deployment
note quotes 69.903/70.012 seconds; this guide uses the final case's exact metrics
instead. The original V3 inputs were unavailable to the October campaign, which
used the package's hash-locked replacement inputs; this is not a byte-identical
reproduction of that earlier workload.

The archived image, input identity, NUMA binding and precision belong to these
results. Validation of the November image on a fresh R9600D host, including
functional output and performance, remains outstanding.

## Troubleshooting and provenance

- Asset verification failure: check the exported model/weights paths and the
  supplied package manifests. Do not substitute a different model or LoRA.
- Device or startup failure: check the selected render nodes, GPU identity,
  permissions, free ports and container logs before submitting requests.
- Slow first request: keep warmup separate from the two formal requests; retain
  the same inputs and runtime settings when comparing performance.
- No output file: inspect task status and logs; the save path must be writable
  through the `/bench` mount.

Source: the owner's `MiniMax-H3_R9600D_LightX2V部署说明.md` on the archive host,
SHA-256 `b137c65c8a92d9ed818fe2d248ca997690229d5df17b62a72eeba436c0a653e7`,
and `minimax-h3-v3-20261024T174500Z.zip`. Final metrics come from
`results/1344x768-8gpu/result.json`, SHA-256
`bcff2d5173d65238202974e92dc06de8d742f3cb8876d11891063ac5c0a3a2fe`.
Environment and precision are recorded in `evidence/host-environment.json`,
`evidence/runtime-probe.json` and `run-spec.json`; model/LoRA and input identities
are recorded in the package's manifests. The archive, raw histories and logs are
kept outside Git. Package-wide integrity was not rehashed during this review.

[Back to R9600D](../README.md)
