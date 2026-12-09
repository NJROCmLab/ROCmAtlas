#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: deploy.sh [--dry-run | --prepare-only]

Set MODEL_DIR to the FP8 checkpoint, AITER_DIR to the validated AITER
worktree, and GPU_DEVICE_0 and GPU_DEVICE_1 to two MI308X render devices.
ATOM_IMAGE selects the locally loaded runtime image. CONTEXT_PROFILE is
native (128K, default) or yarn (1M). RESULTS_DIR defaults to ~/qwen38-results.
CONTAINER_NAME and API_PORT default to qwen38-flash-next and 19380.
--prepare-only verifies the dependencies and prepares the attention overlay.
EOF
}

case "${1:-start}" in
  -h|--help) usage; exit 0 ;;
  start|--dry-run|--prepare-only) ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }

: "${MODEL_DIR:?Set MODEL_DIR to the full FP8 checkpoint directory}"
: "${AITER_DIR:?Set AITER_DIR to the validated AITER worktree}"
: "${GPU_DEVICE_0:?Set GPU_DEVICE_0 to the first MI308X render device}"
: "${GPU_DEVICE_1:?Set GPU_DEVICE_1 to the second MI308X render device}"
gpu_device_0=$(readlink -f -- "$GPU_DEVICE_0")
gpu_device_1=$(readlink -f -- "$GPU_DEVICE_1")
validated_image=sha256:aed1fd3930e4ad546f3f3d789b07e9e248d4b45ea876d30020cbb7eb4b2c4826
image=${ATOM_IMAGE:-$validated_image}
container=${CONTAINER_NAME:-qwen38-flash-next}
api_port=${API_PORT:-19380}
engine_port=30152
results_dir=${RESULTS_DIR:-"$HOME/qwen38-results"}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
attention_module=/opt/venv/lib/python3.12/site-packages/atom/model_ops/attentions/qwen4_exp_attn.py
overlay="$results_dir/.overlay/qwen4_exp_attn.py"
[[ $api_port =~ ^[1-9][0-9]{0,4}$ ]] && (( api_port <= 65535 && api_port != engine_port )) || {
  printf 'Invalid API_PORT: %s\n' "$api_port" >&2
  exit 2
}

case "${CONTEXT_PROFILE:-native}" in
  native) context=(--max-model-len 131072 --max-num-seqs 32) ;;
  yarn)
    context=(--max-model-len 1048576 --max-num-seqs 8 --hf-overrides
      '{"max_position_embeddings":1048576,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144}}')
    ;;
  *) printf 'CONTEXT_PROFILE must be native or yarn.\n' >&2; exit 2 ;;
esac

command=(
  docker run -d --pull never --name "$container"
  --device /dev/kfd --device "$gpu_device_0" --device "$gpu_device_1"
  --group-add video --ipc=host --network bridge
  --publish "127.0.0.1:$api_port:$api_port"
  -e CUDA_VISIBLE_DEVICES=0,1 -e GPU_ARCH_LIST=gfx942 -e ATOM_ENABLE_REPLAYSSM=0
  --mount "type=bind,source=$MODEL_DIR,target=/models/qwen,readonly"
  --mount "type=bind,source=$AITER_DIR,target=/app/aiter-test"
  --mount "type=bind,source=$overlay,target=$attention_module,readonly"
  --mount "type=bind,source=$results_dir,target=/results"
  --log-opt max-size=50m --log-opt max-file=3
  --entrypoint python3 "$image" -m atom.entrypoints.openai_server
  --model /models/qwen --trust-remote-code -tp 2 --enable-expert-parallel
  "${context[@]}" --max-num-batched-tokens 8192
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching
  --server-port "$api_port" --port "$engine_port" --method mtp --num-speculative-tokens 3
  --torch-profiler-dir /results/profile
)

if [[ ${1:-} == --dry-run ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit
fi

[[ $MODEL_DIR == /* && $AITER_DIR == /* && $results_dir == /* ]] || {
  printf 'MODEL_DIR, AITER_DIR and RESULTS_DIR must be absolute paths.\n' >&2
  exit 2
}
if [[ ! -c $gpu_device_0 || ! -c $gpu_device_1 || $gpu_device_0 -ef $gpu_device_1 ]]; then
  printf 'Select two distinct MI308X render devices.\n' >&2
  exit 2
fi
(
  cd "$MODEL_DIR"
  sha256sum --check --strict <<'EOF'
c22eb0a053eed62e18f0184d3ca62d3798f208c3e00b9feee939fc3dbacdc8ca  config.json
0419e2c2dfbb925257d7409405433a793cf7ff7d96f3eba882a815ec6d9fe7a6  model.safetensors.index.json
EOF
)
(
  cd "$AITER_DIR"
  sha256sum --check --strict <<'EOF'
3d03a00ffb499cdc421d44b50926b33c6ce4ff6a1f22b7808bfe161ef1145d97  aiter/ops/qsa.py
bb98757b317f987ae4dd57d04b865ac1a42757e953eebb381f8e7b43239d84e7  3rdparty/composable_kernel/include/ck/tensor_operation/gpu/element/moe_silu.hpp
EOF
)
python3 - "$MODEL_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
with (root / "model.safetensors.index.json").open() as index:
    shards = set(json.load(index)["weight_map"].values())
missing = sorted(name for name in shards if not (root / name).is_file())
if missing:
    sys.exit("Missing checkpoint shards: " + ", ".join(missing))
PY
image_id=$(docker image inspect "$image" --format '{{.Id}}')
if [[ $image_id != "$validated_image" ]]; then
  printf 'Runtime image mismatch: expected %s, got %s\n' "$validated_image" "$image_id" >&2
  exit 2
fi

mkdir -p -- "$results_dir/.overlay"
staging_dir=$(mktemp -d "$results_dir/.overlay/prepare.XXXXXX")
source_container=
cleanup() {
  if [[ -n $source_container ]]; then
    docker rm "$source_container" >/dev/null
  fi
  rm -rf -- "$staging_dir"
}
trap cleanup EXIT
source_container=$(docker create --pull never --entrypoint python3 "$image")
docker cp "$source_container:$attention_module" "$staging_dir/qwen4_exp_attn.py"
(
  cd "$staging_dir"
  sha256sum --check --strict <<'EOF'
943e9dc065344997cda7c2b8013f4da4369c93941770cede99a4bf7b5933815b  qwen4_exp_attn.py
EOF
  patch --batch --forward --fuzz=0 qwen4_exp_attn.py "$script_dir/qsa-long-prefill.patch"
  sha256sum --check --strict <<'EOF'
b8865c246b8ada59578f78a0feb5c7024d41e5258f87bf032b1e40dae9b75f2d  qwen4_exp_attn.py
EOF
)
chmod 0644 "$staging_dir/qwen4_exp_attn.py"
mv -f -- "$staging_dir/qwen4_exp_attn.py" "$overlay"
docker rm "$source_container" >/dev/null
source_container=
if [[ ${1:-} == --prepare-only ]]; then
  printf 'Prepared %s\n' "$overlay"
  exit
fi
"${command[@]}"
