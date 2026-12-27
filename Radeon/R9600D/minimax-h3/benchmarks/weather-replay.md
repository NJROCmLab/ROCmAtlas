# Replaying the 45-second weather forecast on 16 R9600D GPUs

[Reproduction guide](../README.md) · [27 measured requests](weather-replay.csv) · [Run evidence and hashes](weather-replay.json) · [Historical timings](../h3-45s-timings.csv)

## What repeated on 27 December 2026?

Three independent service starts on the original node completed the nine-shot forecast within the historical **426.374 s** raw assembly time. All three delivered 1,080 frames of 1344 × 768 H.264 at 24 fps, 32 kHz stereo AAC and 19 bilingual cue checks. The delivery check returned `OK`. Visual quality remains **REVIEW**.

| Run | Startup | DiT | Requests | Last shot checked | Raw assembly¹ | Bilingual export¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | 87.041 | 355.645 | 422.566 | — | 426.374 | 466.849 |
| Local build | 103.506 | 285.277 | 349.496 | 352.075 | 372.4 | 386.7 |
| Loopback registry pull | 101.296 | 284.341 | 349.945 | 352.504 | 373.0 | 387.1 |
| Docker Hub pull | 103.330 | 284.748 | 350.566 | 353.124 | 373.1 | 393.4 |

¹ All times are seconds. Startup precedes the first request. DiT is included in the nine requests. Elapsed columns start at the first request. For the three replays, the launcher measures through the last per-shot check and writes `wall.json` immediately afterward. We estimated first submission from that file's modification time minus `first_request_through_last_check_s`. Subtract that start from `long/assembly.json → end_unix` and `timing-caption.json → wall`. Both elapsed estimates for each replay include the launcher's service teardown and setup for post-processing. Run `python3 -B weather-clock.py "$WORK"` from this directory after [validating a new export](../README.md#weather). The [helper](weather-clock.py) requires the original receipt timestamps. The numbers are individual runs. They do not isolate a speedup from repackaging.

## Which parts can others repeat?

* We checked all 34 inherited layers against the [upstream Linux AMD64 manifest](https://hub.docker.com/r/vllm/vllm-openai-rocm) under the release's pinned index. We excluded the original private build layer. The four replacement layers contained 8,775 allowlisted runtime files, two verification files and seven removals of outdated base files. We checked hashes and reviewed scanner findings against public package archives.
* The sanitized manifest is `sha256:153560b8284e9063870a7cdc1b1c7a996852889cb56a408e429cdaea728b55bf`. The second run used a loopback registry, streamed and verified its config and all 38 layer blobs, then pulled by digest. Docker could reuse cached layers. The third run used the [public Docker Hub tag](https://hub.docker.com/r/rocmatlas/rocm_vllm/tags?name=gfx1201-minimax-h3-omni034-hf8-45s-v1) with an empty Docker client configuration. We checked the tag against the expected manifest, pulled by digest and ran the entire workflow with that pin. A separate anonymous download verified the config and all four new layer blobs against their SHA-256 digests and sizes, independently of the Docker cache. The [offline archive instructions](../README.md#2-provision-one-gpu-runtime) require a separately supplied archive.
* We verified the named [v1 kit](https://github.com/NJROCmLab/ROCmAtlas/releases/tag/r9600d-h3-45s-v1) and used a fresh workspace and new outputs each time. The last two workspaces used the ZIP downloaded directly from GitHub. For all three runs we used existing model files, merged weights, matching TP4 projections, the sign adapter and authorized finishing assets. A bare installation with only the ZIP cannot reproduce this delivery.
* Each job followed the weather CLI in the guide. The container supplied FFmpeg and FFprobe. All nine field sets, prompt bytes, first frames and spatial schedules matched the originals. Each rank logged eight forwards per shot, for 72 distinct distributed steps per run. All three edits used automatic speech alignment. The signed master contains manual timing corrections.

## Where to review

| Run against the signed master | Mean SSIM-All | Mean PSNR (dB) | Lowest SSIM at | Near-static flags | Lip-sync review |
| --- | ---: | ---: | ---: | ---: | --- |
| Local build | 0.8140 | 23.68 | 7.125 s | 20 | 38.883–40.013 s |
| Loopback registry pull | 0.8137 | 24.10 | 16.708 s | 12 | 38.883–40.013 s |
| Docker Hub pull | 0.8263 | 24.95 | 36.667 s | 10 | 36.493–37.452 s, 38.883–40.013 s |

FFmpeg compared all 1,080 aligned frames at native resolution, using the arithmetic means of the per-frame YUV SSIM `All` and `psnr_avg` fields. The local build and loopback replays averaged **0.8249 SSIM-All against each other**. The kit compared decoded frame hashes and stereo PCM separately. No replay reproduced the approved master byte-for-byte. These metrics locate changes and do not establish a quality grade.

At 7.125 s in the local render, rain strands already appear while the original cloud is still descending. Check the low-motion section around 8.4–10 s and the presenter's framing and speech around 37–40 s. The near-static detector flags small adjacent-frame changes in downsampled images. Count these as review points, not confirmed freezes. In the Docker Hub replay at 39.167 s, the background map labels look softer than in the master. Check the close-up and speech manually before approving a new export.
