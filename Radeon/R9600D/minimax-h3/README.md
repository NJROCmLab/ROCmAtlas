# MiniMax-H3 on AMD Radeon AI PRO R9600D

| Choose a workflow | What you will generate | Where to start |
| --- | --- | --- |
| Howard · felt weather forecast | Nine new shots, tracked map and badge text, aligned speech and 19 bilingual cues | [Weather instructions](#weather) · [ComfyUI graph](h3-45s-howard.json) |
| Red paper boat | Eight new shots and a new ending, or a five-second replacement on the approved edit | [Boat instructions](#boat) · [ComfyUI ending graph, take01](h3-45s-boat-take01.json) |
| LightX2V Turbo | A separate 4-step first/last-frame workflow on 2, 4, 8 or 16 GPUs | [Deployment guide](lightx2v.md) · [Results](lightx2v-results.csv) |

The two films use **MiniMax-H3 FL2VA + HyperFlow 31B, 8 steps, 16 × R9600D 32 GB, 1344 × 768, 24 fps**. Each film contains 1,080 frames and stereo audio at 32 kHz. Howard reached raw assembly in **426.374 s**. The boat's first cut took **433.003 s**. [Timing boundaries](#measurements) explain how the final edits differ.

[Release v1](https://github.com/NJROCmLab/ROCmAtlas/releases/tag/r9600d-h3-45s-v1) · [18 selected prompts, seeds and guides](h3-45s-requests.json) · [19 timing records](h3-45s-timings.csv) · [Verification](#verification) · [Benchmarks](benchmarks/) · [Fresh inference checks](benchmarks/weather-replay.md)

## Choose the image

Both films use the same inference environment. The **Docker Hub runtime** supplies the GPU software. The named GitHub ZIP supplies the launcher, engine overlays and inputs. The remaining tags below are local. The historical GPU runtime, weights and licensed finishing assets require separate provisioning.

| Image | How to obtain it | What it runs |
| --- | --- | --- |
| [`rocmatlas/rocm_vllm:gfx1201-minimax-h3-omni034-hf8-45s-v1`](https://hub.docker.com/r/rocmatlas/rocm_vllm/tags?name=gfx1201-minimax-h3-omni034-hf8-45s-v1) | Pull the pinned manifest below. Offline tag `atlas-h3-clean:45s-v2`. | Sanitized inference environment. See [audit and fresh weather replays](benchmarks/weather-replay.md). |
| `h3-contract-omni:0.34.0` | Original operator's verified `h3-contract-omni.tar` | The measured inference runtime for both films. Default in the launcher. |
| `rocmatlas-h3-rebuild:0.34.0` | Build from the pinned public sources below | Compatible GPU runtime for a new host. Record its own timings and quality. |
| `rocmatlas-h3-inference:45s-v1` | Build locally with `image/Inference.Dockerfile` from either runtime, following `image/PAYLOAD.md` | GPU runtime plus the kit. Still needs the host workspace, model files and media. |
| `rocmatlas-h3-payload:45s-v1` | [Download the Docker data archive](https://github.com/NJROCmLab/ROCmAtlas/releases/download/r9600d-h3-45s-v1/rocmatlas-h3-payload-45s-v1.tar) | Offline kit verification and extraction only. It cannot generate video. |

**Recorded stack** · Linux AMD64, gfx1201, ROCm 10.0.0, RCCL 2.30.4, PyTorch 2.13.0+rocm10.0.0, vLLM 0.34.0+rocm100, vLLM-Omni 0.34.0. The launcher requests 865 GiB of host memory and 24 GiB of shared memory. Use Python 3.11+, Bash, Docker with access to `/dev/kfd` and all 16 render nodes, FFmpeg and FFprobe. Reserve an idle node.

## 1. Get the kit and check it offline

Download the [named ZIP](https://github.com/NJROCmLab/ROCmAtlas/releases/download/r9600d-h3-45s-v1/rocmatlas-h3-45s-v1.zip) and [checksums](https://github.com/NJROCmLab/ROCmAtlas/releases/download/r9600d-h3-45s-v1/SHA256SUMS.release). GitHub's automatic source ZIP only contains the repository. The named ZIP has the worker, engine files, build scripts and 22 PNGs used for 28 input references.

```bash
set -euo pipefail
grep '  rocmatlas-h3-45s-v1.zip$' SHA256SUMS.release | sha256sum -c -
unzip rocmatlas-h3-45s-v1.zip
cd h3-45s
export KIT="$PWD" WORK="$HOME/h3-replay-v1"
sha256sum -c SHA256SUMS
python3 -B validate.py
python3 -B image/image.py self-test
python3 -B comfy/test_graphs.py
```

Use a fresh `WORK` outside the kit, without spaces. If you have the authorized original migration directory, set `ARCHIVE` to that directory. It must contain `Howard-8/` and `RedBoat-8/`. The kit's `runtime/post-assets.json` lists the required files and hashes. Missing assets stop the corresponding stage. Offline checks alone do not certify a new video.

## 2. Provision one GPU runtime

**Recommended for a new host.** On Linux AMD64 pull the versioned image, verify the digest, then launch using the immutable reference. The image ID exposed by Docker can be the manifest or config digest. Keep `H3_IMAGE` and `H3_IMAGE_ID` exported through all subsequent steps. Continue with step 3.

```bash
repo=docker.io/rocmatlas/rocm_vllm
tag=gfx1201-minimax-h3-omni034-hf8-45s-v1
digest=sha256:153560b8284e9063870a7cdc1b1c7a996852889cb56a408e429cdaea728b55bf
docker pull "$repo:$tag"
docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$repo:$tag" | grep -Fx "rocmatlas/rocm_vllm@$digest"
export H3_IMAGE="$repo@$digest"
docker pull "$H3_IMAGE"
export H3_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$H3_IMAGE")"
docker run --rm --network none --entrypoint python3 "$H3_IMAGE" /opt/h3-check/check_runtime.py
```

**Sanitized runtime, offline archive.** For operators with the audited archive, run the commands below from its directory. The ZIP does not contain this archive. Otherwise use the public source build below. Choose one runtime and keep both environment variables in the same shell through generation and post-processing.

```bash
echo '9187c5f937df4f017375ad2a04ff6ea6c44dc17c6b4c7d1e8b890220c41f728a  atlas-h3-clean-45s-v2.tar' | sha256sum -c -
docker load -i atlas-h3-clean-45s-v2.tar
export H3_IMAGE=atlas-h3-clean:45s-v2
export H3_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$H3_IMAGE")"
case "$H3_IMAGE_ID" in
  sha256:153560b8284e9063870a7cdc1b1c7a996852889cb56a408e429cdaea728b55bf|sha256:6213cc7e34517a02d5b57de7a927f0d304f39fca531f694339ffadbcf5359190) ;;
  *) echo 'Unexpected image ID' >&2; exit 1 ;;
esac
docker run --rm --network none --entrypoint python3 "$H3_IMAGE" /opt/h3-check/check_runtime.py
cd "$KIT"
```

**Alternative source build.** Run from `$KIT`. The build pins [vLLM-Omni 06a28821](https://github.com/vllm-project/vllm-omni/commit/06a28821a7f72bdb436c3df656b10f67fded0846) and the vLLM ROCm base digest in `image/Dockerfile`. Set `H3_PYPI=pypi` to use PyPI instead of the default Tsinghua mirror.

```bash
bash image/build.sh rocmatlas-h3-rebuild:0.34.0
export H3_IMAGE=rocmatlas-h3-rebuild:0.34.0
export H3_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$H3_IMAGE")"
docker run --rm --network none --entrypoint python3 "$H3_IMAGE" /opt/h3-check/check_runtime.py
```

**Original runtime.** Operators with the authorized Docker save can use this route instead. If the image is already present, run just `unset` and `check`. For the optional combined image, set both environment variables above to the combined image tag and its actual ID.

```bash
unset H3_IMAGE H3_IMAGE_ID
python3 -B image/image.py load /mnt/archive/h3-contract-omni.tar \
  --sha256 368b440f79a023385b735f4a5362eac36f10a0770dbef89be2a787dd802ef6b1
python3 -B image/image.py check
```

## 3. Prepare the shared workspace and weights

For a restored workspace, set `KIT` to the extracted `h3-45s` directory. If an authorized restore has already populated `$WORK/R9600-H3-Migration` and `$WORK/H3-assets`, go straight to a film below. Otherwise run once from `$KIT`. The archive option copies the verified weather adapter. Without an archive, supply the adapter separately for Howard.

```bash
cd "$KIT"
if [[ -n "${ARCHIVE:-}" ]]; then
  python3 -B prepare.py --work "$WORK" --archive "$ARCHIVE"
else
  python3 -B prepare.py --work "$WORK"
fi
cd "$WORK/R9600-H3-Migration"
python3 -B migrate.py dry weather --out "$WORK/dry-weather"
```

Obtain [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) and [HyperFlow 31B v1.0](https://huggingface.co/VideoRebirthAI/hyperflow/tree/5bde94d7de3e78dafa2abc43ee2f280a1cb244e8) under their terms. The model root must include both `FL2VA/` and the original `transformer/`. Replace the example paths below. Skip merging and calibration only with the matching `FL2VA/`, `merged/`, `merge-receipt.json`, `two-time.safetensors` and `projection-tp4/` already installed in `$WORK/H3-assets`.

```bash
python3 -B weights.py merge --model /mnt/models/MiniMax-H3 \
  --adapter /mnt/models/hyperflow/minimax_h3_hyperflow_8step_v1.0.safetensors
python3 -B migrate.py preflight capture --out "$WORK/pre-capture"
python3 -B migrate.py generate capture --out "$WORK/capture"
python3 -B weights.py pack --capture "$WORK/capture"
```

Calibration is a separate job. Check `gpus.json` after each preflight. The launcher sorts by NUMA node and PCI address. The recorded HIP order was `8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7`. Set `ATLAS_HIP_ORDER` only after mapping those physical groups on your machine. Keep one GPU job active at a time and use new output directories for retries.

<a id="weather"></a>
## 4A. Howard · felt weather forecast

Supply `$WORK/H3-assets/h3-city-vae-r128.safetensors` and the authorized host voice, mix, font and four mouth-reference clips. If your restore already installed those inputs, omit `--source "$ARCHIVE"` from the asset check. The command sequence generates all nine shots and renders the bilingual delivery.

```bash
cd "$WORK/R9600-H3-Migration"
python3 -B post.py assets --group weather --source "$ARCHIVE"
python3 -B migrate.py preflight weather --out "$WORK/pre-weather"
python3 -B migrate.py generate weather --out "$WORK/weather-nine"
python3 -B post.py howard --raw "$WORK/weather-nine" --out "$WORK/weather-delivery"
# The image supplies FFmpeg and FFprobe for this check. Use absolute paths.
docker run --rm --network none -v "$WORK:$WORK:ro" -v "$KIT:/kit:ro" --entrypoint python3 \
  "${H3_IMAGE:-h3-contract-omni:0.34.0}" -B /kit/validate.py --weather "$WORK/weather-nine" \
  --final "$WORK/weather-delivery/Howard-45s-bilingual.mp4" > "$WORK/report.json"
cat "$WORK/report.json"
```

Review the map border, city names, Howard badge, speech and 19 subtitle cues. The output folder includes `Howard.srt`, `Howard.ass` and timing receipts. The recorded `--manual-sync` option applies to the historical raw take only. Check lip movement at 36.493 s and 38.883 s before reusing those offsets.

<a id="boat"></a>
## 4B. Red paper boat

**Generate a new 45-second cut.** Place the [recorded CROWN adapter](https://huggingface.co/S3ckn11g0r/CROWN-H3-Perfect-Hands-Eyes-Anatomy/tree/80b98b172efc94f3da437098b129a3a383b62e6a) at `$WORK/H3-assets/crown.safetensors`. Reserve over 95 GiB of additional disk space for fusion. Keep the fusion directory while its symlink is in use. Skip `post.py fuse` only if the verified fused weights are already present.

```bash
cd "$WORK/R9600-H3-Migration"
python3 -B migrate.py preflight boat --out "$WORK/pre-boat"
python3 -B migrate.py generate boat --out "$WORK/boat-first8"
python3 -B post.py fuse --out "$WORK/crown-build"
python3 -B migrate.py preflight ending --out "$WORK/pre-ending"
python3 -B migrate.py generate ending --out "$WORK/boat-last"
python3 -B post.py assemble --raw "$WORK/boat-first8" --ending "$WORK/boat-last" --out "$WORK/boat-preview"
python3 -B "$KIT/validate.py" --boat "$WORK/boat-first8" --ending "$WORK/boat-last" \
  --final "$WORK/boat-preview/preview.mp4"
```

**Replace only the ending.** The [take01 graph](h3-45s-boat-take01.json) keeps the approved first 40 seconds and soundtrack. Install `locked.mp4` with `python3 -B post.py assets --group ending --source "$ARCHIVE"`. Use the ComfyUI route below. The archived take02 is not the selected ending.

**Replay the historical cut repair.** This requires the exact signed source, the kit's `rife_ifnet.py` and [RIFE 4.22.lite](https://huggingface.co/elfgum/RIFE-4.22.lite) at `$WORK/H3-assets/rife/flownet.pkl`. From the migration directory, install the source with `python3 -B post.py assets --group continuity --source "$ARCHIVE"`, then run `python3 -B post.py boat --out "$WORK/boat-joins"`. Check `RedBoat-45.mp4` and `review.html` around 20 s, 25 s and the handoff at 40.167 s. New footage needs its own cut review.

## 5. Run a ComfyUI graph instead of the corresponding CLI job

Use `comfy/README.md` in the kit for installation. Copy `comfy/custom_nodes/r9600d_h3` into your ComfyUI checkout's `custom_nodes/` and restart ComfyUI with a fresh private `H3_BRIDGE_DIR`. Use the same queue path, `WORK` and image settings in the worker terminal. Select **one** worker command from `$KIT/comfy`, wait for `Ready`, import the matching JSON and queue once.

```bash
cd "$KIT/comfy"
# Howard, all nine shots
python3 -B worker.py weather --work "$WORK" --bridge "$H3_BRIDGE_DIR" --out "$WORK/weather-run"
# Or the boat replacement, last five seconds only
python3 -B worker.py ending --work "$WORK" --bridge "$H3_BRIDGE_DIR" --out "$WORK/ending-run"
```

<a id="measurements"></a>
## What took 426 seconds?

The weather forecast took **426.374 seconds** from the first request after service readiness to the raw nine-shot assembly. The first boat assembly took **433.003 seconds**. Finishing work and review were tracked separately.

| Recorded run | Service ready (s) | Sum of requests (s) | DiT within requests (s) | Raw assembly from first request (s) |
| --- | ---: | ---: | ---: | ---: |
| Howard, felt weather forecast | 87.041 | 422.566 | 355.645 | 426.374 |
| Red paper boat, initial edit | 80.776 | 428.477 | 353.789 | 433.003 |
| Boat, replacement shot 9 | Separate session | 62.078 | 49.362 | No continuous timing |

To calculate these timings for a fresh weather run, save [weather-clock.py](benchmarks/weather-clock.py) and run `python3 -B weather-clock.py "$WORK"` immediately after validation. The v1 launcher stops its timer after checking the ninth output. The helper estimates the raw and bilingual milestones from the original, untouched receipts. See the [replay study](benchmarks/weather-replay.md) for timing and quality limits.

The first bilingual weather export took 466.849 s from the first request. The approved edit reached 608.036 s including review waits and revisions. The chosen boat shots span two sessions. Their request times total 447.419 s. The CSV marks the rejected ninth shot and the new ending. Never add DiT time to the request time.

### How the production run worked

1. Start from [MiniMax-H3 FL2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) and [31B HyperFlow 8-step v1.0](https://huggingface.co/VideoRebirthAI/hyperflow/tree/5bde94d7de3e78dafa2abc43ee2f280a1cb244e8). Use Euler, seed 1101, shift 12/3 and guidance 1. Generate nine native 124-frame segments. Keep 120 frames per segment to obtain 1,080 frames. Audio is 32 kHz stereo.
2. Use TP4 × Ring4, Ulysses 1, text TP8, selective FP8 linear layers and ring attention, BF16 elsewhere, all 50 transformer blocks resident, compact AdaLN and 16-way tiled VAE decoding. The packer validates 51 projection tables across 16 ranks. Record eight forwards per rank, counting a distributed step once.
3. Pool the target grid 2 × 2 inside blocks 3–46 on the first three steps of weather shots 2, 3, 7, 9 and boat shots 1, 2, 3, 6, 7. Restore the dense grid for the remaining five steps. Use full-grid processing throughout the other shots.
4. For Howard, apply the sign adapter at 0.48 on shots 1, 4, 6 and 8, stabilize map lettering and the name badge, align the reviewed audio and render 19 bilingual cues. For the boat, keep the first eight shots and replace the ending using CROWN at 0.75 with guides at frames 40 and 80. The selected graph uses take01. The separate RIFE repair is tied to the signed cut and preserves the 24 fps output rate.

<a id="verification"></a>
## Source-host replay · 26 December 2026

| Evidence | Result |
| --- | --- |
| Runtime and inputs | Reassembled all 35 OCI layers with the original manifest ID. Verified all 18 prompts and 28 image references. The two delivery files decoded to 1,080 frames each. |
| GPU prerequisites | Verified 16 gfx1201 devices and mounts for weather, boat, calibration and revised ending. Repacked 51/51 projection files byte-for-byte and rebuilt all 160 CROWN target updates. |
| Workflow tests | Three UI/API graph pairs, ten simulated node calls and a rejected stale take. The combined local inference image passed the package checks and weather device preflight. |
| Forecast replay | The post-processing run with the original raw clips and signed offsets reproduced the approved bilingual MP4 byte-for-byte. |
| Boat replay | Both repairs produced an identical new file. The PCM matched the approved audio. Only frame 964 (zero-based, 40.167 s) differed. Exact file comparison failed. Review the hand and boat at that point. |

The 26 December tests covered preflight and finishing. [The subsequent weather study](benchmarks/weather-replay.md) generated nine fresh shots per run on the same host. The kit preserves the strict historical comparison and reports visual quality separately.

[Optimization study](benchmarks/h3-optimization.md) · [P0 submission tracker](benchmarks/h3-optimization.md#p0-submission-tracker) · [R9600D](../README.md)
