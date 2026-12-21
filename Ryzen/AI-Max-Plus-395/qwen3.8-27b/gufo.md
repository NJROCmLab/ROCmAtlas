# Qwen3.8-27B — Gufo on Ryzen AI Max+ 395

**Configuration** · UD-Q4_K_XL · one Radeon 8060S · DFlash2 Q4_K_M with up to 7 neural draft tokens

Use this experimental build to reproduce concurrent text generation on gfx1151. Five native Linux runs with no explicit seed averaged **96.88 output tok/s at C4** and **120.57 at C8**, including reasoning.

**Check output agreement before deployment.** In a [separate comparison with stock Gufo v0.42.0 using seed 7](https://github.com/hxhbluestar/gufo/blob/27193b076d7162c7958b08ddb59f33d7ecda4d75/docs/internal/models/qwen3.8-27b/GFX1151-DFLASH2.md#serving-results), this prototype matched **7 of 40 responses at C4** and **7 of 40 at C8**. A match required identical answer text, reasoning text and completion token count. This measures reproducibility. See the [numerical limits](#limitations-and-troubleshooting) and check accuracy on your own workload.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | AMD Ryzen AI Max+ 395, integrated Radeon 8060S (gfx1151), 128 GB shared memory, one GPU, no tensor parallelism |
| Memory | Linux reported 512 MiB VRAM and 120 GiB GTT capacity. These share physical RAM. The BIOS UMA setting was not recorded. |
| Software | Ubuntu 24.04.5 x86-64, Linux 7.0.0-43-generic, amdgpu with KFD, ROCm 7.2.0. A separate driver package version was not recorded. |
| Engine | [Gufo 0.42.0 + WMMA3 source](https://github.com/hxhbluestar/gufo/commit/2f4b8dd76101e01c321ec680e0495e67f9fbde3a), based on [v0.42.0](https://github.com/gufo-org/gufo/releases/tag/v0.42.0), Qwen extension only |
| Model | [Qwen3.8-27B GGUF](https://modelscope.cn/models/unsloth/Qwen3.8-27B-GGUF/files) with [DFlash2 GGUF](https://modelscope.cn/models/z-lab/Qwen3.8-27B-DFlash2-GGUF/files) and the companion BF16 vision projector. Only text requests were measured. |
| Precision | UD-Q4_K_XL target, Q4_K_M draft. Tiled verification uses FP16 operands with FP32 accumulation, plus Q8_1 activations on eligible paths. Attention KV uses FP16 and recurrent state uses FP32. |
| Serving | Eight sessions of 4,096 tokens each, RAM prompt cache off, thinking on, no shared prefix |
| Client | Python 3.12, EvalScope 1.15.1, Transformers 5.27.0, Tokenizers 0.23.3 |

The optimization packs 400 quantized matrices once at load time. These copies need an extra **15.76 GiB**. The greedy planner distributes verification work across requests in 16-row tiles, using each request's history, lookup matches and draft confidence. It reserves anchors and uses a total budget of 64 rows for up to four peers and 80 for five to eight. The prompt scheduling unit and per-session prompt workspace are 1,536 tokens. The configured context stays at 4,096.

## Pull the deployment image

```bash
docker pull docker.io/library/ubuntu:24.04
```

This image supplies the OS. Mount the compiled executable, matching libraries and downloaded weights read-only. The native Linux results below predate this container check. On December 14, 2026 the container passed executable version and service help checks. A container inference run has no recorded throughput here.

| Docker identity | SHA-256 |
| --- | --- |
| Registry index | `168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391` |
| Linux amd64 manifest | `b7521181b30c566b297c6b60a0a59124213353c05552c67c76285ffef2866486` |
| Local image ID reported by Docker 29.9.2 | `168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391` |
| Linux amd64 config | `c847a562cd51fccc7a4a756c7afe6fba01e5249a7c8d611e7501137f4bcbb7bd` |

## Build the measured revision

Use Bash on an idle Linux host. Install the [Gufo source prerequisites](https://github.com/gufo-org/gufo/blob/v0.42.0/docs/install.md#build-from-source), including ROCm development libraries with gfx1151 support, XRT headers, the ROCTx profiler SDK, Git, curl and Python venv. The reference used GCC 13.3.0, CMake 3.28.3, Ninja 1.11.1 and Rust 1.100.1. Set the three SDK roots to your installation paths. If the profiler SDK lives outside the ROCm tree, set `ROCTX_ROOT` to the prefix containing `include/` and `lib/librocprofiler-sdk-roctx.so`. The reference used a separate SDK prefix. Inference uses the GPU.

Run the commands in a new Bash session from an empty working directory. The build records the base revision in `gufo --version`. Verify the full prototype commit separately. Build paths can change the binary hash.

```bash
set -euo pipefail
export ROOT="$PWD" ROCM_PATH=/opt/rocm-7.2.0 XRT_ROOT=/opt/xilinx/xrt
export ROCTX_ROOT="$ROCM_PATH" HIP_PATH="$ROCM_PATH"
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$XRT_ROOT/lib"
export MODEL_DIR="$ROOT/models" APP="$ROOT/app" PORT=8000
export NO_PROXY=127.0.0.1,localhost
mkdir -p "$MODEL_DIR" "$APP/hostlib"
git init -q gufo
git -C gufo remote add origin https://github.com/hxhbluestar/gufo.git
revision=2f4b8dd76101e01c321ec680e0495e67f9fbde3a
git -C gufo fetch --depth=1 origin "$revision"
git -C gufo checkout --detach FETCH_HEAD
test "$(git -C gufo rev-parse HEAD)" = "$revision"
(
  cd gufo
  cmake --preset release -DGUFO_EXTENSIONS=qwen -DGUFO_BUILD_TOOLS=ON \
    -DGUFO_RELEASE_VERSION=0.42.0+wmma3 -DGUFO_REVISION=4c07096a292d2ae55860fab8996bac94c3f8f513 \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/amdclang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DHIP_ROOT_DIR="$ROCM_PATH" \
    -DROCM_PATH="$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DGUFO_XRT_COREUTIL_LIBRARY="$XRT_ROOT/lib/libxrt_coreutil.so" \
    -DGUFO_XRT_INCLUDE_DIR="$XRT_ROOT/include" -DROCTX_INCLUDE_DIR="$ROCTX_ROOT/include" \
    -DROCTX_LIBRARY="$ROCTX_ROOT/lib/librocprofiler-sdk-roctx.so"
  cmake --build --preset release --parallel 4 --target gufo
  cp build/release/gufo "$APP/gufo"
)
LD_LIBRARY_PATH="$ROCM_PATH/lib" ldd "$APP/gufo" > "$ROOT/linked.txt"
if grep 'not found' "$ROOT/linked.txt"; then exit 1; fi
awk '$2=="=>" && $3 ~ /^\/(usr\/)?lib\/x86_64-linux-gnu\// &&
     $1 !~ /^(libc|libm|libpthread|librt|libdl)\.so/ {print $3}' "$ROOT/linked.txt" |
  while read -r dep; do cp -L "$dep" "$APP/hostlib/"; done
"$APP/gufo" --version
```

## Download and verify the model

One model configuration requires three files. The server loads the projector from the same directory as the target. These ModelScope file revisions match the [Gufo model lock](https://github.com/gufo-org/gufo/blob/v0.42.0/src/models/qwen/models.lock.json) by SHA-256. Neither the container nor this repository includes weights.

```bash
target=Qwen3.8-27B-UD-Q4_K_XL.gguf
draft=Qwen3.8-27B-DFlash2-Q4_K_M.gguf
fetch_gguf() {
  local repo=$1 rev=$2 file=$3
  curl -fL --retry 3 -C - "https://modelscope.cn/models/$repo/resolve/$rev/$file" \
    -o "$MODEL_DIR/$file"
}
fetch_gguf unsloth/Qwen3.8-27B-GGUF 035cd4b52d5c0dd62e017e83f2cc93d212bb02b5 "$target"
fetch_gguf z-lab/Qwen3.8-27B-DFlash2-GGUF 3a81fd8ff9232e5c562fc2fa34a584a6f1056b46 "$draft"
fetch_gguf unsloth/Qwen3.8-27B-GGUF 41e5718e405d18d3d82d2bf455d4dd177b4e1769 mmproj-BF16.gguf
(cd "$MODEL_DIR" && sha256sum -c -) <<'SUM'
2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211  Qwen3.8-27B-UD-Q4_K_XL.gguf
1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd  Qwen3.8-27B-DFlash2-Q4_K_M.gguf
83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53  mmproj-BF16.gguf
SUM
```

## Start the service

Set `PORT` to a free host port before starting either server. The reference used 8000. Select a render node that belongs to the 8060S. These commands use the shell variables from the build and download steps.

```bash
render=/dev/dri/renderD128
docker run --rm --read-only --tmpfs /tmp:rw,mode=1777 \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" \
  --group-add "$(stat -c %g "$render")" --device /dev/kfd --device "$render" \
  --name gufo-qwen27-check -d -p "127.0.0.1:$PORT:8000" \
  -v "$APP:/opt/app:ro" -v "$ROCM_PATH/lib:/opt/rocm/lib:ro" \
  -v "$MODEL_DIR:/models:ro" -e HOME=/tmp -e GUFO_MODELS_DIR=/models \
  -e LD_LIBRARY_PATH=/opt/rocm/lib:/opt/app/hostlib \
  -e GUFO_VERIFY_WMMA=1 -e GUFO_VERIFY_WMMA_MIN=9 -e GUFO_DRAFT_CAP=7 \
  docker.io/library/ubuntu:24.04 /opt/app/gufo serve llm \
  --model "/models/$target" --speculative dflash2 --dflash-model "/models/$draft" \
  --sessions 8 --context 4096 --cache-ram-bytes off \
  --served-model-name Qwen3.8-27B -i 0.0.0.0 -p 8000
curl -fsS --retry 90 --retry-delay 2 --retry-connrefused "http://127.0.0.1:$PORT/health"
docker logs gufo-qwen27-check 2>&1 | grep 'event=qwen_verify_panels'
curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"What is 5 + 7? Give the number only."}],"temperature":0,"reasoning_effort":"none","max_tokens":64}'
docker stop gufo-qwen27-check
```

Expect a successful health response, a nonempty assistant answer and `event=qwen_verify_panels mode=fp16 bytes=16926842880 tensors=400`. Stop the container before reproducing the native measurements.

## Reproduce the native benchmark

Use a clean Python environment on the host. The tokenizer comes from [Qwen/Qwen3.8-27B](https://modelscope.cn/models/Qwen/Qwen3.8-27B/files). These ten files were verified against the test tokenizer.

```bash
cd "$ROOT"
python3.12 -m venv client
client/bin/python -m pip install evalscope==1.15.1 transformers==5.27.0 \
  tokenizers==0.23.3 modelscope==1.40.3 numpy==2.5.5 openai==3.66.0
tok=Qwen/Qwen3.8-27B
mkdir -p "$tok"
rev=6e218df9c23850fe143662112737b1fcb62ee880
for f in chat_template.jinja config.json configuration.json generation_config.json \
         merges.txt preprocessor_config.json tokenizer.json tokenizer_config.json \
         video_preprocessor_config.json vocab.json; do
  curl -fsSL --retry 3 "https://modelscope.cn/models/$tok/resolve/$rev/$f" -o "$tok/$f"
done
sha256sum -c - <<'SUM'
0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3  Qwen/Qwen3.8-27B/tokenizer.json
SUM
```

Run five pairs on an otherwise idle machine. Each pair starts one native server, measures C4 then C8 and shuts down that server. A one-time Linux advisory call releases clean target-file pages after loading. Run the block in a fresh results directory each time.

```bash
run_root=$(mktemp -d "$ROOT/measurements.XXXXXX")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GUFO_VERIFY_WMMA=1 GUFO_VERIFY_WMMA_MIN=9 GUFO_DRAFT_CAP=7
for round in 1 2 3 4 5; do
  (
    pair="$run_root/run$round"
    mkdir -p "$pair/home"
    export HOME="$pair/home" GUFO_MODELS_DIR="$MODEL_DIR"
    LD_LIBRARY_PATH="$ROCM_PATH/lib" "$APP/gufo" serve llm \
      --model "$MODEL_DIR/$target" --speculative dflash2 --dflash-model "$MODEL_DIR/$draft" \
      --sessions 8 --context 4096 --cache-ram-bytes off \
      --served-model-name Qwen3.8-27B -i 127.0.0.1 -p "$PORT" >"$pair/server.log" 2>&1 &
    server=$!
    trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
    curl -fsS --retry 90 --retry-delay 2 --retry-connrefused "http://127.0.0.1:$PORT/health"
    kill -0 "$server"
    grep -F 'event=qwen_verify_panels mode=fp16 bytes=16926842880 tensors=400' "$pair/server.log"
    python3.12 - "$MODEL_DIR/$target" <<'PY'
import os, sys
with open(sys.argv[1], "rb") as f:
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
    for c in 4 8; do
      mkdir -p "$pair/c$c"
      cd "$pair/c$c"
      ln -s "$ROOT/Qwen" Qwen
      "$ROOT/client/bin/evalscope" perf --api openai --model Qwen3.8-27B \
        --url "http://127.0.0.1:$PORT/v1/chat/completions" --dataset random \
        --parallel "$c" --number 40 --warmup-num 40 --prefix-length 0 \
        --min-prompt-length 1024 --max-prompt-length 1024 \
        --min-tokens 1024 --max-tokens 1024 --tokenizer-path Qwen/Qwen3.8-27B
    done
  )
done
```

## Performance results

The [result CSV](gufo-results.csv) uses the [ROCmAtlas performance columns](../../../BENCHMARK_RESULTS_FORMAT.md). Each figure is the arithmetic mean of five native EvalScope results per concurrency, including the five individual run p99s. The table rounds the CSV values.

| Concurrency | Mean / p99 TTFT (ms) | Mean / p99 TPOT (ms) | Mean / p99 E2E (s) | Output (tok/s) | Input + output (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 2367.53 / 5265.88 | 44.15 / 99.34 | 30.44 / 59.73 | 96.88 | 221.80 |
| 8 | 2476.18 / 4587.93 | 67.47 / 164.35 | 44.86 / 115.53 | 120.57 | 276.43 |

| Test setting | Value |
| --- | --- |
| Measurement date / runtime | December 13, 2026, native Gufo 0.42.0 + WMMA3 on one Radeon 8060S |
| Dataset / workload | EvalScope 1.15.1 random single-turn prompts over the streaming OpenAI-compatible chat API |
| Input / output | 1,024 requested input and 1,024 output tokens. Observed prompt means 1,024.38 / 1,024.93 and output means 794.18 / 793.46 at C4 / C8. Actual prompt lengths ranged from 1,023 to 1,078. |
| Concurrency / parallelism | 4 then 8 requests in flight with eight server sessions and one iGPU |
| Requests / rounds | 40 scored requests per point × 5 runs. All 400 succeeded. Each scored group contained 40 distinct messages. |
| Warmups | One client probe and 40 warmup requests before each scored group, excluded from metrics |
| Request rate / seed | Uncapped rate (−1), no explicit seed |
| Sampling / cache | Temperature 0, default thinking, early stops allowed by the server. 72 / 74 early stops at C4 / C8. Zero reported prompt cache hits. |
| Metrics / units | TTFT ends at first streamed chunk. TPOT excludes the first token. ITL measures streamed chunk intervals. E2E covers request start through completion. Output counts all generated tokens including reasoning over the scored wall interval. Latencies in the CSV are milliseconds. |

For each point check `benchmark_summary.json` for 40 successes, zero failures and zero KV cache hits. Use `benchmark_percentile.json` for the 99% row. Average each native field across the five runs and convert latency seconds to milliseconds for the CSV. The separate median output values were 98.46 and 125.03 tok/s. The [Gufo technical discussion](https://github.com/gufo-org/gufo/discussions/2049) uses an additional fixed-seed comparison. That series is excluded from this CSV.

## Limitations and troubleshooting

- **Output quality.** At C4, 75/200 responses contained a visible answer. At C8, 76/200 did. The remaining responses contained reasoning only. Test the intended prompts and output budget before using throughput as a capacity estimate.
- **Numerical drift.** Against strict execution in the same binary, 624/626 full-vocabulary rows kept the top token and 4/626 were byte-identical. The two changes were the same history and position at different verification widths. Three exact GPU checks failed with acceleration. Both modes scored 21/24 on a small separate short-answer check with thinking disabled. See the [measurements and diagnostic tool](https://github.com/hxhbluestar/gufo/blob/27193b076d7162c7958b08ddb59f33d7ecda4d75/docs/internal/models/qwen3.8-27b/GFX1151-DFLASH2.md).
- **Diagnosing a changed token.** The [single-history probe](https://github.com/hxhbluestar/gufo/blob/27193b076d7162c7958b08ddb59f33d7ecda4d75/docs/internal/models/qwen3.8-27b/GFX1151-DFLASH2.md#single-history-reproduction) reproduced both changes using one 1,019-token input built from public Gufo source. Restoring the 1,024-token FP16 prefill threshold recovered the strict top choice for that example. Only one of 83 logits vectors then matched byte for byte. The published throughput uses the 768-token threshold. Changing it requires a new benchmark.
- **Memory.** If the panel event shows `mode=fallback` or another tensor count, check free memory, GTT capacity, model hashes and the three environment variables. Exclude that run from comparisons. The integrated GPU shares bandwidth and power with other workloads. The reference host had concurrent video activity.
- **Runtime.** For a missing library, check `linked.txt` and the ROCm library mount, including the rocBLAS and hipBLASLt data directories. For device access failures, verify render and KFD permissions. A successful CLI check alone does not validate inference.
