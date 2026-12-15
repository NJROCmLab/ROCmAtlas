# Unlimited-OCR 2 — llama.cpp HIP on Ryzen AI Max+ 395

**Windows x64** · Radeon 8060S (gfx1151) · Q4_K_M · four or eight workers

For Linux, use the [Ubuntu 24.04 HIP package and guide](ubuntu-hip.md).

[Download Windows ZIP](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-hip-v1.0.0/Unlimited-OCR2-gfx1151-Windows-x64-HIP-v1.0.0.zip) · [Checksums](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-hip-v1.0.0/SHA256SUMS.txt) · [Native source and build scripts](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-hip-v1.0.0/Unlimited-OCR2-gfx1151-native-source-v1.0.0.zip) · [Chinese quick start](Readme_CN.md)

Turn a local PDF into page files and one ordered text file with layout tags. Start with **four workers** when sharing the GPU. Try **eight workers** for a dedicated OCR job. On a Ryzen AI Max+ PRO 395 the two profiles averaged **2.546 and 2.393 seconds per page** over 210 pages drawn from 14 repeated originals. These are document averages. A single page includes startup costs.

**Ryzen AI Max+ 495** is a candidate for the same gfx1151 build. Confirm the GPU and run the sample below before testing a representative PDF. All [published measurements](windows-hip-results.csv) are from the 395.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Hardware | AMD Ryzen AI Max+ PRO 395, one integrated Radeon 8060S, 128 GB shared system memory. BIOS UMA allocation, GTT limits and sustained power were unrecorded. |
| Platform | Windows 11 x64, build 26300, AMD display driver 32.0.32029.2010. Native Windows process with WDDM GPU Process Memory counters. |
| Engine | [llama.cpp b11913](https://github.com/ggml-org/llama.cpp/tree/7aca0d2ea8d92b56911233b822db01f9fbb1ae50) with the gfx1151 patch, built with the ROCm 7.2 Windows toolchain. [Windows HIP v1.0.0](https://github.com/NJROCmLab/ROCmAtlas/releases/tag/ryzen-unlimited-ocr2-hip-v1.0.0) bundles the runtime, Python 3.12.9 and selected pywin32 311 components. |
| Model | [Baidu Unlimited-OCR 2](https://huggingface.co/baidu/Unlimited-OCR-2) via [RX5950XT's pinned GGUF conversion](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/tree/1e3e5f3e82435578cd1e3c191673e1444b617f52). Weights are fetched during setup. |
| Precision | Mixed Q4_K_M language model, F16 projector, F16 K/V caches. HIP uses operator-specific mixed precision. |
| Runtime | One model and one vision encoder per batch, four hardware queues, one page per context. Flash attention enabled, 2,048 context tokens, up to 1,500 generated tokens per page, token batch 256 and microbatch 32. |
| PDF input | PyMuPDF 1.27.2.3 at 145 DPI, up to 128 pages per process. Each worker owns its decoder state. No cross-page context. |

## Install on Windows

Use a short writable ASCII path. Allow about 10 GiB of free disk space for setup plus space for temporary page images and output. The prebuilt package uses the installed Radeon display driver. It runs directly in PowerShell without a container, a separate Python installation or a development SDK.

1. Download the **Windows ZIP** above. In PowerShell, start in the folder containing the downloaded ZIP. Use a fresh destination.

```powershell
$zip = Join-Path (Get-Location) 'Unlimited-OCR2-gfx1151-Windows-x64-HIP-v1.0.0.zip'
$expected = '276b13437afb7098d8828be681a6905367af6daf7f07574c0e688b494f3ef84b'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP checksum mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath C:\OCR -ErrorAction Stop
Set-Location -LiteralPath C:\OCR\Unlimited-OCR2-gfx1151
```

2. Review `NOTICE.md` for component terms, including [PyMuPDF licensing](https://pypi.org/project/PyMuPDF/1.27.2.3/). Setup retrieves about 3 GB from Hugging Face and PyPI, verifies SHA-256 and packs the weights locally. Subsequent OCR runs can work offline.

```powershell
.\setup.cmd
if ($LASTEXITCODE) { throw 'Setup failed' }
.\verify.cmd
if ($LASTEXITCODE) { throw 'Verification failed' }
.\check.cmd
```

3. Look for the intended device, for example `ROCm0: AMD Radeon(TM) 8060S Graphics`. On a multi-GPU machine check which device the job uses in the batch log before interpreting results. Stop here if the GPU is missing.

### Offline installation

On a connected computer download these three files into one folder. Preserve filenames and transfer the folder with the Windows ZIP.

- [Unlimited-OCR-2-Q4_K_M.gguf](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/resolve/1e3e5f3e82435578cd1e3c191673e1444b617f52/Unlimited-OCR-2-Q4_K_M.gguf)
- [mmproj-Unlimited-OCR-2-F16.gguf](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/resolve/1e3e5f3e82435578cd1e3c191673e1444b617f52/mmproj-Unlimited-OCR-2-F16.gguf)
- [pymupdf-1.27.2.3-cp310-abi3-win_amd64.whl](https://files.pythonhosted.org/packages/44/47/5fb10fe73f96b31253a41647c362ea9e0380920bddf16028414a051247fc/pymupdf-1.27.2.3-cp310-abi3-win_amd64.whl)

After extracting, replace the online setup step with `.\setup.cmd --offline D:\offline`, using your folder path. Then run `.\verify.cmd` and `.\check.cmd`. Setup accepts only the pinned files. The expected SHA-256 of the locally packed model is `1fc958f76ce711c0d5b8ec7a65c329ff5a365eb744d756c62935b59b32883ca6`.

## Check a three-page sample

```powershell
.\ocr.cmd .\samples\smoke.pdf --out .\smoke-result --workers 4 --gpu-budget-gib 6 --record-hashes
if ($LASTEXITCODE) { throw 'OCR failed' }
$r = Get-Content -LiteralPath .\smoke-result\result.json -Raw -Encoding UTF8 | ConvertFrom-Json
if (!$r.complete -or ($r.completed_pages -join ',') -ne '1,2,3') { throw 'Incomplete result' }
Get-Content -LiteralPath .\smoke-result\ocr.txt -Encoding UTF8
```

Expect three inventory lines with **120, 240 and 360 units** in order. Tags such as `<PAGE>`, `<BLOCK>` and `<FORK>` preserve layout information. Check the batch log for a ROCm model buffer. This short test checks installation, ordering and basic recognition. Use a longer job to measure throughput.

## Process a document and resume

Replace the paths with your PDF and a **new** output directory. Without a page range the launcher processes the whole PDF. For a quick check on a longer file add `--first-page 1 --pages 14`. For the smaller profile use `--workers 4 --gpu-budget-gib 6`.

```powershell
.\ocr.cmd D:\docs\input.pdf --out D:\ocr-results\job01 --workers 8 --queues 4 --gpu-budget-gib 8 --batch-pages 128 --record-hashes
```

The command exits after merging the pages. To stop a job, press Ctrl+C and let the process exit. Keep the entire output folder. After an interruption, repeat the original command with `--resume`.

```powershell
.\ocr.cmd D:\docs\input.pdf --out D:\ocr-results\job01 --workers 8 --queues 4 --gpu-budget-gib 8 --batch-pages 128 --record-hashes --resume
```

The launcher verifies the PDF, binaries, models, driver, machine, configuration and recorded page hashes. It reuses verified pages and isolates unrecorded files. Use a new folder after changing settings or the driver. Missing pages after a failed batch can be retried individually, first at 2,048/1,500 context/output tokens and then at 4,096/3,000. A GPU guard stop requires attention before retrying.

| Output | What to inspect |
| --- | --- |
| `result.json` | Require `complete` to be true. Compare `completed_pages` with the entire requested range. Review retries and warnings. |
| `pages/`, `ocr.txt` | Check the individual page files and the merged text in physical page order. |
| `checkpoint.json`, `run-history/` | Retain the checkpoint for recovery. A resume archives the previous status and leaves `seconds_per_page` null. |
| `*.memory.csv`, `*.log` | Inspect GPU committed bytes, device placement, per-page tokens and completion flags. Treat the output folder as sensitive. |

## Performance results

[windows-hip-results.csv](windows-hip-results.csv) contains both runs. Each completed 210 pages without retries. The merged text was byte-identical across the two runs. That comparison measures consistency. Accuracy requires a separate reference.

| Workers | Budget (GiB) | Sampled stop (GiB) | Total (s) | s/page | Peak committed (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 6 | 5.70 | 534.734 | 2.546 | 5.546 |
| 8 | 8 | 7.60 | 502.563 | 2.393 | 6.434 |

| Test setting | Value |
| --- | --- |
| Measurement dates | 2026-12-01 for four workers, 2026-12-02 for eight. Same 395 system, engine and model described above. |
| Input | First 210 physical pages of a repeated PDF, 14 original pages repeated 15 times. Batches of 128 and 82 pages. The original input is excluded from the release. |
| Runs | One fresh job per profile, four hardware queues each. Separate warmups and power mode were unrecorded. Greedy sampling, per-page state reset. |
| Time | Launcher `total_seconds` includes input checks, rendering, two process launches with model loading, decoding, checkpointing and merging. It excludes setup, outer interpreter startup and final teardown. Divide by 210 for mean seconds per page. |
| Memory | Maximum sampled WDDM GPU Process Memory **Total Committed** for the OCR child process across batches. Samples are roughly 100 ms apart. GiB = bytes / 2³⁰. System RAM and other applications are outside this counter. |

To compare profiles on a file of at least 210 pages, use separate output paths and keep the input, driver and power mode fixed. Use the same two commands on a 495 to establish its own baseline.

```powershell
.\ocr.cmd D:\docs\test.pdf --first-page 1 --pages 210 --batch-pages 128 --queues 4 --workers 4 --gpu-budget-gib 6 --out D:\ocr-results\run4 --record-hashes
if ($LASTEXITCODE) { throw 'Four-worker job failed' }
.\ocr.cmd D:\docs\test.pdf --first-page 1 --pages 210 --batch-pages 128 --queues 4 --workers 8 --gpu-budget-gib 8 --out D:\ocr-results\run8 --record-hashes
if ($LASTEXITCODE) { throw 'Eight-worker job failed' }
foreach ($dir in 'D:\ocr-results\run4','D:\ocr-results\run8') {
    $r = Get-Content -LiteralPath (Join-Path $dir 'result.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if (!$r.complete -or $r.resumed -or ($r.completed_pages -join ',') -ne ((1..210) -join ',')) { throw "Check $dir" }
    $peak = (@($r.batches) + @($r.retries) | Where-Object { $_ } | Measure-Object -Property gpu_peak_bytes -Maximum).Maximum
    $r | Select-Object workers,total_seconds,seconds_per_page,ocr_sha256,@{Name='peak_GiB';Expression={[math]::Round($peak / 1GB, 3)}}
}
```

## What the patch changes

- Setup groups Q/K/V and interleaves expert gate/up tensors once, preserving the quantized values. The packed layout is specific to this model revision.
- The HIP backend fuses selected routing, KV gather and expert operations to reduce intermediate writes and kernel launches. The package sets these switches in `app/tuning.py`.
- The worker pool shares the language model and vision encoder. Vision prefill is serialized to protect the shared buffers. Independent decoding can overlap across pages.

The [native source ZIP](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-hip-v1.0.0/Unlimited-OCR2-gfx1151-native-source-v1.0.0.zip) contains a consolidated patch against b11913, the two worker entry points, a build script and instructions. Its SHA-256 is `c8f23f1df45fa5bbfc2b219d66e75ecdfa97e9601213d23e4bca0d20e8be89e1`. The Windows ZIP includes the Python launcher and weight packer in `app/`.

## Limitations and troubleshooting

- **Memory pressure.** The 6 and 8 GiB targets trigger a sampled stop at 5.70 and 7.60 GiB. Allocations may exceed those thresholds between samples. Start with four workers when sharing the GPU. Co-running with a language server was outside this benchmark.
- **Missing counters or GPU.** Check the display driver, Windows GPU Process Memory counters and the result of `.\check.cmd`. Keep the bundled DLLs together. If setup fails a checksum, re-download the named input and run verification again.
- **Document quality.** Inspect first, middle and last pages and both sides of each batch boundary. Check dense pages for truncation, blank pages for invented text, and tables for shifted cells. Compare key IDs, dates and amounts against hand-checked references. A completed job can still contain transcription errors.

[Back to Ryzen AI Max+ 395](../README.md)
