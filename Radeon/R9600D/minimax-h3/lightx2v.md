# MiniMax-H3 on R9600D with LightX2V

Deploy the `fl2av` first/last-frame audio-video pipeline on **2, 4, 8 or 16
Radeon AI PRO R9600D GPUs (gfx1201, 32 GB per GPU)**. The package provides
**832 × 480** and **1344 × 768** configurations, each producing 124 frames at
24 fps with four denoising steps.

The same image can serve different GPU counts, but **changing only
`--nproc_per_node` is insufficient**. Select the matching configuration, device
list, TP/SP layout, offload strategy and runtime environment together.

**Validation status:** all eight archived cases used the same October image.
The manual procedure below uses a different November image and has not been
validated end-to-end on a fresh host for any GPU count. The
[result CSV](lightx2v-results.csv) contains all 16 formal requests from the final
October 24, 2026 matrix. This documentation update ran no inference.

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
| Historical image, all eight cases | `sha256:74224be7ca2a78801febb40a90f867b791fd2e12c9b1ff1a2079a3786a81ee82` |
| November deployment image ID | `sha256:c216801fe387bc8528ef6702fdc7c6d905565a560068d4111d7d6fc9af71e95e` (local image metadata checked during the documentation review) |

Obtain the package, model directory and LoRA weights separately; they are not
hosted in this repository and no public package download is supplied. The
package contains all eight configurations, inputs and asset manifests. A bare
upstream LightX2V checkout does not contain all the packaged changes. The model
revision is identified by the package's per-file SHA-256 manifests rather than
a recorded public revision ID.

Use Docker, working ROCm device access, the selected number of available R9600D
GPUs, `unzip`, Python 3.11+ (for the asset checker), `curl`, `numactl`, `lspci`,
`ss` and `ffprobe`. Build a fresh device/NUMA map on the target host; the machine
storing the archive does not establish the deployment hardware.

## Pull the deployment image

**Docker Hub image: pending confirmation.** The source guide supplies only the
Alibaba Cloud reference below. This is retained as the source registry procedure;
a Docker Hub pull command is not yet available for this method.

Authenticate to the source registry if required, then pull:

```bash
export H3_IMAGE='crpi-f1u1q4ng6g4sjo5l.cn-hangzhou.personal.cr.aliyuncs.com/cube_rocm/radeon:gfx1201-minimax-h3-lightx2v-20261112-1701'
docker pull "$H3_IMAGE"
docker image inspect "$H3_IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
```

An immutable remote manifest digest was not independently verified in this
review. Record the pulled image ID and registry digest when reproducing. The
same November image is intended for all configurations below, but the October
timings must not be assigned to it without measurements.

## Prepare assets

Run in Bash, replacing the absolute host paths. Keep the exported variables in
the same shell for subsequent steps.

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
test -f "$H3_BENCH/inputs/first-frame.png"
test -f "$H3_BENCH/inputs/last-frame.png"
test -f "$H3_BENCH/inputs/prompt.txt"
cd "$H3_BENCH"
python3 scripts/verify_assets.py
```

The checker honors `H3_MODEL_DIR` and `H3_WEIGHTS_DIR`, verifies recorded
model/LoRA files, root model configurations and bundled inputs, and writes a
receipt inside the package. It reads weight files without launching inference.
Use the bundled inputs for comparison with the archived results.

## Select a GPU count and resolution

Both resolutions have a separate configuration for each GPU count:
`configs/832x480-{2,4,8,16}gpu.json` and
`configs/1344x768-{2,4,8,16}gpu.json`.

| GPUs | TP × SP | Text encoder offload | VAE offload | `HSA_USE_SVM` | `NCCL_P2P_DISABLE` | Historical CPU/memory binding |
| ---: | --- | --- | --- | ---: | ---: | --- |
| 2 | TP2 × SP1 | Block | Yes | 1 | 0 | NUMA node 0 |
| 4 | TP2 × SP2 | Block | No | 1 | 1 | NUMA node 0 |
| 8 | TP4 × SP2 | No | Yes | 1 | 1 | NUMA node 0 |
| 16 | TP8 × SP2 | No | No | 0 | 1 | Unbound |

All cases use `NCCL_PROTO=Simple` and `NUMPY_MADVISE_HUGEPAGE=0`. The 16-GPU
case also uses `GLOO_SOCKET_IFNAME=lo` and package-specific GPU condition
transport. Four-GPU cases enable owned video postprocessing. Other kernel and
offload choices are stored in the selected JSON; preserve the complete file.
The CSV records the GPU topology and offload settings. Full runtime policies
and configuration verification are documented here.

Select one case; the example uses eight GPUs at 768p:

```bash
export H3_GPUS=8
export H3_WIDTH=1344
export H3_HEIGHT=768
case "$H3_GPUS" in
  2) H3_SVM=1; H3_P2P_DISABLE=0 ;;
  4|8) H3_SVM=1; H3_P2P_DISABLE=1 ;;
  16) H3_SVM=0; H3_P2P_DISABLE=1 ;;
  *) echo 'Choose 2, 4, 8 or 16 GPUs' >&2; exit 1 ;;
esac
case "${H3_WIDTH}x${H3_HEIGHT}" in
  832x480|1344x768) ;;
  *) echo 'Choose 832x480 or 1344x768' >&2; exit 1 ;;
esac
export H3_CASE="${H3_WIDTH}x${H3_HEIGHT}-${H3_GPUS}gpu"
export H3_CONTAINER="minimax-h3-${H3_CASE}"
mkdir -p "$H3_BENCH/output" "$H3_BENCH/cache/server/$H3_CASE"
python3 - <<'PYTHON'
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ['H3_BENCH'])
spec = json.loads((root / 'run-spec.json').read_text())
case = next(c for c in spec['cases'] if c['id'] == os.environ['H3_CASE'])
config_bytes = (root / case['config']).read_bytes()
assert hashlib.sha256(config_bytes).hexdigest() == case['config_sha256']
config = json.loads(config_bytes)
assert config['parallel']['tensor_p_size'] * config['parallel']['seq_p_size'] == int(os.environ['H3_GPUS'])
assert config['size'] == [int(os.environ['H3_HEIGHT']), int(os.environ['H3_WIDTH'])]
print(case['config'], case['config_sha256'])
PYTHON
```

The request `size` is `[height, width]`. GPU count determines both the number of
worker processes and the TP/SP topology; do not edit only the process count in
an eight-GPU configuration.

## Map devices and launch

Inspect the target host, confirm the product identity and PCI/NUMA placement,
and select the required number of unique render nodes:

```bash
ls -l /dev/kfd /dev/dri/renderD*
lspci -nn | grep -Ei 'amd|display|vga'
numactl --hardware
ss -ltn | grep -E ':18092|:18093' || true
```

Replace the example render list below with the target's map. For 2, 4 or 16 GPUs,
provide exactly 2, 4 or 16 nodes respectively. For 2/4/8-GPU cases, select a
suitable CPU/memory NUMA node after inspecting the target's topology; `0` matches
the archived configuration. The 16-GPU case remains unbound.

```bash
H3_RENDER_DEVICES=(128 129 130 131 132 133 134 135)
[[ "${#H3_RENDER_DEVICES[@]}" -eq "$H3_GPUS" ]]
[[ "$(printf '%s\n' "${H3_RENDER_DEVICES[@]}" | sort -u | wc -l)" -eq "$H3_GPUS" ]]
H3_DEVICE_ARGS=()
for n in "${H3_RENDER_DEVICES[@]}"; do
  test -c "/dev/dri/renderD$n"
  H3_DEVICE_ARGS+=(--device "/dev/dri/renderD$n")
done
H3_VISIBLE_DEVICES=$(seq -s, 0 "$((H3_GPUS - 1))")
H3_CPU_ARGS=()
H3_EXTRA_ENV=()
if [[ "$H3_GPUS" -eq 16 ]]; then
  H3_EXTRA_ENV+=(-e GLOO_SOCKET_IFNAME=lo)
else
  H3_NUMA_NODE=0
  H3_CPUSET=$(cat "/sys/devices/system/node/node${H3_NUMA_NODE}/cpulist")
  H3_CPU_ARGS+=(--cpuset-cpus "$H3_CPUSET" --cpuset-mems "$H3_NUMA_NODE")
fi

docker run -d --name "$H3_CONTAINER" \
  --restart=no --network host --ipc host \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  --device /dev/kfd "${H3_DEVICE_ARGS[@]}" "${H3_CPU_ARGS[@]}" \
  --group-add "$(stat -c '%g' /dev/kfd)" \
  --group-add "$(stat -c '%g' "/dev/dri/renderD${H3_RENDER_DEVICES[0]}")" \
  --mount "type=bind,src=$H3_BENCH,dst=/bench" \
  --mount "type=bind,src=$H3_MODEL_DIR,dst=/models/MiniMax-H3,readonly" \
  --mount "type=bind,src=$H3_WEIGHTS_DIR,dst=/weights,readonly" \
  -e HIP_VISIBLE_DEVICES="$H3_VISIBLE_DEVICES" \
  -e ROCR_VISIBLE_DEVICES="$H3_VISIBLE_DEVICES" \
  -e HSA_USE_SVM="$H3_SVM" -e NCCL_P2P_DISABLE="$H3_P2P_DISABLE" \
  -e NCCL_PROTO=Simple -e NUMPY_MADVISE_HUGEPAGE=0 \
  -e OMP_NUM_THREADS=1 -e PLATFORM=amd_rocm -e TZ=UTC \
  -e LIGHTX2V_CACHE_DIR="/bench/cache/server/$H3_CASE" \
  "${H3_EXTRA_ENV[@]}" \
  --entrypoint torchrun "$H3_IMAGE" \
  --standalone --nproc_per_node="$H3_GPUS" -m lightx2v.server \
  --model_cls minimax_h3 --model-variant fl2av \
  --model_path /models/MiniMax-H3 \
  --config_json "/bench/configs/$H3_CASE.json" \
  --host 127.0.0.1 --port 18092 --metric_port 18093
```

Use one case at a time on the selected GPUs. To change GPU count or resolution,
stop and remove your container, repeat case/device selection and launch again.
Ports 18092/18093 must be free; these explicit arguments override the image's
default ports 18094/18095.

Check startup logs and wait for readiness:

```bash
docker logs --tail 100 "$H3_CONTAINER"
curl --noproxy '*' -fsS http://127.0.0.1:18092/health
```

Expected health response: `{"status":"ok"}`. Health alone does not validate
generation or performance.

## Generate and validate an audio-video sample

The client bypasses proxies for the local service. File paths in the payload
are container paths. Use a new task ID and output filename for each request.

```bash
export H3_TASK_ID="manual-${H3_CASE}-001"
export H3_OUTPUT_FILE="$H3_TASK_ID.mp4"
python3 - <<'PYTHON'
import json
import os
from pathlib import Path
import urllib.request

root = Path(os.environ['H3_BENCH'])
body = {
    'task_id': os.environ['H3_TASK_ID'],
    'task': 'fl2av',
    'prompt': (root / 'inputs/prompt.txt').read_text().strip(),
    'seed': 42,
    'image_path': '/bench/inputs/first-frame.png',
    'last_frame_path': '/bench/inputs/last-frame.png',
    'save_result_path': '/bench/output/' + os.environ['H3_OUTPUT_FILE'],
    'num_frames': 124,
    'size': [int(os.environ['H3_HEIGHT']), int(os.environ['H3_WIDTH'])],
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

Use the `task_id` returned by the server to poll until success. The request above
specifies `H3_TASK_ID`; update that variable if the returned ID differs. The
output filename remains `H3_OUTPUT_FILE`. Inspect it only after generation finishes:

```bash
curl --noproxy '*' -fsS "http://127.0.0.1:18092/v1/tasks/$H3_TASK_ID/status"
ffprobe -v error -show_streams -show_format "$H3_BENCH/output/$H3_OUTPUT_FILE"
```

Check the selected dimensions, 124 frames at 24 fps (about 5.167 seconds), and an
audio stream. For a benchmark, complete one warmup and then two independent
formal requests serially, keeping the same inputs, seed, configuration and
`reuse=false`. Use server timing metrics; HTTP submission time is not generation
latency. The package disables condition and text-encoder conditioning reuse.

Stop and remove this deployment when finished or before changing case:

```bash
docker stop "$H3_CONTAINER"
docker rm "$H3_CONTAINER"
```

## Historical final test matrix

The CSV contains **8 cases × 2 formal requests = 16 rows**, with warmups and
intermediate attempts excluded. All cases used the same historical image,
seed 42, 124 frames, 24 fps, four steps and the bundled inputs. Each case had one
warmup before two serial formal requests. All times below are the archive's
server `total_cost_s`, in seconds:

| Resolution | GPUs | TP × SP | Formal 1 total (s) | Formal 2 total (s) |
| --- | ---: | --- | ---: | ---: |
| 832 × 480 | 2 | TP2 × SP1 | 59.680403 | 59.802316 |
| 832 × 480 | 4 | TP2 × SP2 | 33.385853 | 33.601528 |
| 832 × 480 | 8 | TP4 × SP2 | 25.909071 | 25.896111 |
| 832 × 480 | 16 | TP8 × SP2 | 16.811617 | 16.852945 |
| 1344 × 768 | 2 | TP2 × SP1 | 194.495074 | 194.874870 |
| 1344 × 768 | 4 | TP2 × SP2 | 108.051986 | 108.652148 |
| 1344 × 768 | 8 | TP4 × SP2 | 69.998324 | 69.896700 |
| 1344 × 768 | 16 | TP8 × SP2 | 48.062909 | 48.011594 |

The CSV contains resolution, GPU count, TP/SP, offload choices and formal run
number, followed by pipeline, total DiT and encoder/decoder timings. `run=1`
and `run=2` are the two formal requests. Shared frame count/rate, step count,
warmup, seed and precision, plus SVM/P2P policy and NUMA binding, are documented
above.
`pipeline_s` is the server's `RUN pipeline` timer and `total_cost_s` its reported
total cost; neither is client wall-clock latency. Blank values mean unrecorded
or inapplicable, not zero.

The archive records all 16 formal outputs as passing full media decode with
video and audio. Its quality review was bounded to one prompt/seed, preview
inspection and objective audio sanity checks; it did not establish broad visual
quality, subjective audio quality or audio/video synchronization. No media was
regenerated or decoded again during this sync.

The original short deployment note quotes 69.903/70.012 seconds for eight-GPU
768p; the table and CSV use the final case records instead. Original historical
V3 inputs were unavailable to the October campaign, which used the package's
hash-locked replacement inputs. This is not a byte-identical reproduction of
that earlier workload. Validation of the November image across all cases on a
fresh R9600D host remains outstanding.

## Troubleshooting and provenance

- Asset failure: check model/weights paths and the supplied manifests; keep the
  model and LoRA matching the package.
- Startup failure: check selected render nodes, GPU identity, NUMA assignment,
  free ports, permissions and container logs before submitting tasks.
- Different GPU count: select the matching JSON, process/device count and
  runtime policy as a unit. Do not reuse the eight-GPU JSON unchanged.
- No output file: inspect task status/logs and the writable `/bench` output path.

Sources are the owner's `MiniMax-H3_R9600D_LightX2V部署说明.md` (SHA-256
`b137c65c8a92d9ed818fe2d248ca997690229d5df17b62a72eeba436c0a653e7`)
and `minimax-h3-v3-20261024T174500Z.zip`. Final metrics come from the eight
`results/<case>/result.json` files. Detailed source records, configuration hashes
and asset identities remain in the package. Environment and precision are
recorded in
`run-spec.json`, `evidence/host-environment.json`, `evidence/runtime-probe.json`
and model/input manifests. Raw histories, logs, media and the archive remain
outside Git. Package-wide integrity was not rehashed during this review.

[Back to R9600D](../README.md)
