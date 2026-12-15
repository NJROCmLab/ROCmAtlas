# Unlimited-OCR 2 — llama.cpp HIP on Ubuntu 24.04 for Ryzen AI Max+ 395

**Ubuntu x86-64** · Radeon 8060S (gfx1151) · Q4_K_M · four or eight workers

[Ubuntu package with native binaries and source](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-ubuntu-hip-v1.0.0/Unlimited-OCR2-gfx1151-Ubuntu-24.04-x86_64-HIP-v1.0.0.tar.gz) · [SHA-256](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-ubuntu-hip-v1.0.0/SHA256SUMS.txt) · [Chinese instructions](Readme_CN.md#ubuntu-2404) · [Windows version](windows-hip.md)

Process a local PDF, save each page and merge the text in page order. The Linux executable uses HIP directly. Start with **four workers**. On a 14-page document the four-worker profile took 46.08 seconds and the eight-worker profile took 48.72 seconds. Both produced identical output.

**Validation scope.** These tests ran on a Ryzen AI Max+ PRO 395 with the Linux package under Ubuntu 24.04.5 **in WSL2**. The package supports a native Linux driver path and a WSL2 path. Native Ubuntu and the Ryzen AI Max+ 495 still need hardware validation. Check the actual GPU on the target machine before benchmarking.

## Environment and configuration

| Item | Recorded configuration |
| --- | --- |
| Machine | Ryzen AI Max+ PRO 395, one Radeon 8060S iGPU, gfx1151, 128 GB shared physical memory. The WSL guest reported approximately 31 GiB of RAM. Power mode and firmware UMA settings were unrecorded. |
| Test environment | Windows 11 host, AMD driver 32.0.32029.2010. Ubuntu 24.04.5 x86-64, Linux 6.6.87.2-microsoft-standard-WSL2, ROCDXG 1.2.2. Native kernel and GTT settings do not apply to this test. |
| Runtime | [Ubuntu HIP v1.0.0](https://github.com/NJROCmLab/ROCmAtlas/releases/tag/ryzen-unlimited-ocr2-ubuntu-hip-v1.0.0), ROCm 7.2.0, Python 3.12.3, PyMuPDF 1.27.2.3. Native ELF binaries and local command-line launcher. |
| Engine | Patched [llama.cpp b11913](https://github.com/ggml-org/llama.cpp/tree/7aca0d2ea8d92b56911233b822db01f9fbb1ae50), built with AMD Clang 22.0.0 and GCC 13.3, targeting gfx1151. HIP graphs, flash attention and MMQ enabled. |
| Model | [Baidu Unlimited-OCR 2](https://huggingface.co/baidu/Unlimited-OCR-2) via [RX5950XT's pinned GGUF conversion](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/tree/1e3e5f3e82435578cd1e3c191673e1444b617f52). Mixed Q4_K_M weights, F16 projector and F16 KV cache. Compute precision depends on the operator. |
| Processing | PyMuPDF at 145 DPI, up to 128 pages per batch. One shared language model and vision encoder per process. Each worker has its own context, greedy sampler and page-local KV. Four hardware queues, token batch 256, microbatch 32, context 2,048, maximum output 1,500 tokens per page. |

## Prepare the machine

Use [AMD's native Linux compatibility information](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html) for the host driver and OS. On native Ubuntu, check that your account can use `/dev/kfd` and the render node for the AMD GPU. In WSL2, check `/dev/dxg`, the Windows driver and [AMD's WSL instructions](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html). Use a local Linux filesystem that supports executables, symlinks, hard links and file locking. In WSL use a directory under `$HOME`.

Install missing Ubuntu prerequisites as needed. Allow about 10 GiB of free space for model preparation, another 6 GiB for the optional runtime and space for temporary images and results.

```bash
sudo apt-get update
sudo apt-get install python3 python3-venv ca-certificates curl libnuma1 libgomp1 libdrm-amdgpu1 libelf1t64
```

Download the named **Ubuntu package** above. The GitHub-generated source archives contain the documentation repository. From the download directory, verify and extract the Linux package into a fresh directory.

```bash
set -e
archive=Unlimited-OCR2-gfx1151-Ubuntu-24.04-x86_64-HIP-v1.0.0.tar.gz
echo "fbd47bde802c36144ce036a36a8de03186b59cd3da3518e42d20292bb83644a5  $archive" | sha256sum -c -
mkdir "$HOME/ocr-ubuntu-v1"
tar -xzf "$archive" -C "$HOME/ocr-ubuntu-v1"
cd "$HOME/ocr-ubuntu-v1/Unlimited-OCR2-gfx1151"
sha256sum -c --quiet MANIFEST.sha256
```

### Select the HIP runtime

- **ROCm already installed.** Use the system ROCm 7.2 runtime with hipBLAS, rocBLAS, hipBLASLt and rocSOLVER. The default location is `/opt/rocm`. If needed, set `export ROCM_PATH=/path/to/rocm`. Run `./check.sh`.
- **Local runtime.** Run `./rocm-local.sh` and then `./check.sh`. This optional script verifies and extracts about 2.7 GB of pinned AMD packages without installing a driver or changing system packages. It keeps common resources and gfx1151 kernels. On WSL it also fetches [ROCDXG v1.2.2](https://github.com/ROCm/librocdxg/releases/tag/v1.2.2). The resulting `.rocm-local/` takes precedence over the system runtime.

Expect `HIP device 0` with `gfx1151` and a matching `ROCm0` entry. On a multi-GPU system select the correct visible GPU before both checking and running. The launcher rejects an architecture override. A missing device or unresolved library must be fixed before processing a document.

## Install the model and run the smoke test

Read `NOTICE.md` for the component terms, including [PyMuPDF licensing](https://pypi.org/project/PyMuPDF/1.27.2.3/). Setup retrieves two model files and the Linux renderer wheel, about 3 GB in total. It verifies the pinned inputs and packs Q/K/V and expert tensors without requantization. The expected packed model SHA-256 is `1fc958f76ce711c0d5b8ec7a65c329ff5a365eb744d756c62935b59b32883ca6`.

```bash
./setup.sh
./verify.sh
./check.sh
./ocr.sh samples/smoke.pdf --out "$HOME/ocr-smoke" --workers 4 --queues 4 --record-hashes
cat "$HOME/ocr-smoke/ocr.txt"
```

Expect the three inventory lines to contain **120, 240 and 360 units** in order. Check the batch log for model placement. The tested run reported `offloaded 13/13 layers to GPU` and a `ROCm0 model buffer`. Model layout tags such as `<PAGE>` and `<FORK>` remain in the text.

### Offline setup

Place the following three unmodified files together. Preserve their filenames and run `./setup.sh --offline /path/to/files` instead of the online setup command. The renderer wheel differs from the Windows wheel. The model and projector inputs are the same.

- [Unlimited-OCR-2-Q4_K_M.gguf](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/resolve/1e3e5f3e82435578cd1e3c191673e1444b617f52/Unlimited-OCR-2-Q4_K_M.gguf)
- [mmproj-Unlimited-OCR-2-F16.gguf](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/resolve/1e3e5f3e82435578cd1e3c191673e1444b617f52/mmproj-Unlimited-OCR-2-F16.gguf)
- [pymupdf-1.27.2.3-cp310-abi3-manylinux_2_28_x86_64.whl](https://files.pythonhosted.org/packages/e4/a0/aa1ee2240f29481a04a827c313333b4ecd8a14d6ac3e15d3f41a30574781/pymupdf-1.27.2.3-cp310-abi3-manylinux_2_28_x86_64.whl)

If the offline machine also needs local ROCm libraries, fetch every URL in the second column of `app/rocm-7.2.0.sha256` on a connected computer. For WSL also fetch [rocdxg-roct_1.2.2_amd64.deb](https://github.com/ROCm/librocdxg/releases/download/v1.2.2/rocdxg-roct_1.2.2_amd64.deb). Keep the original filenames. Run `./rocm-local.sh --offline /path/to/debs` on the target. Then repeat verification and the device check.

## Process a document and recover an interrupted job

Use an existing PDF and a new output directory. By default the launcher processes the entire PDF. To try an eight-worker job, change `--workers 4` to `--workers 8` and supply a new output directory.

```bash
./ocr.sh "$HOME/docs/input.pdf" --out "$HOME/ocr-job-01" --workers 4 --queues 4 --batch-pages 128 --record-hashes
```

The process exits once it merges the pages. To interrupt the job press Ctrl+C and wait for the process to exit. Keep the complete directory. For an interrupted four-worker job, repeat the command with `--resume`.

```bash
./ocr.sh "$HOME/docs/input.pdf" --out "$HOME/ocr-job-01" --workers 4 --queues 4 --batch-pages 128 --record-hashes --resume
```

Checkpoints record the input, model, engine, launcher, host information and configuration. On resume the launcher checks the saved pages and isolates unrecorded files. Use a new directory after changing the PDF, execution environment or parameters. If a batch leaves missing pages, the launcher can retry them individually, first at 2,048/1,500 context/output tokens and then at 4,096/3,000.

- Inspect `result.json` for `complete`, the exact list in `completed_pages`, retries and warnings. A resumed job leaves `seconds_per_page` null.
- Read `ocr.txt` for merged output and `pages/` for individual physical pages. A page uses an independent context. Review cross-page tables and split paragraphs against the PDF.
- Save `checkpoint.json` and `run-history/` for recovery. Protect the job directory as carefully as the original PDF. It can contain document text and machine information.

## Performance results

[ubuntu-hip-results.csv](ubuntu-hip-results.csv) separates the article from the synthetic functional test. All measurements below used the Linux HIP build **in WSL2** on 2026-12-15.

| Input | Workers | Pages | Total seconds | Seconds per page | Peak child RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Article | 4 | 14 | 46.081 | 3.291 | 2.319 |
| Article | 8 | 14 | 48.724 | 3.480 | 2.319 |
| Short synthetic inventory | 4 | 210 | 184.415 | 0.878 | 2.321 |

**Start with four workers for this workload.** Both article runs produced byte-identical merged output, and four workers finished sooner. A separate comparison with Windows showed differences in block coordinates and some text. Matching the two Linux runs establishes consistency. Check accuracy against a human-reviewed reference.

| Test setting | Value |
| --- | --- |
| Input and repetition | First 14 physical pages of an article PDF, one fresh run per worker count. The original article is excluded. The synthetic check used 70 copies of the included three-page sample, one fresh job in two batches of 128 and 82. |
| Scheduling | One job at a time, four hardware queues. Single shared model, serialized image prefill, concurrent page decoding. The smoke test preceded the article jobs. No separate warmup rounds were timed. |
| Timing | `total_seconds` includes file fingerprinting, rendering, batch launches, model loading, OCR, checkpointing and merging. It excludes setup, the separate HIP device check, interpreter startup and final teardown. Divide by requested pages for a successful fresh job. |
| Memory | Maximum child-process RSS from `/proc/<pid>/status`, sampled about every 100 ms. This measures resident host memory. The tested WSL environment exposed no AMDGPU DRM memory counters. |
| Validation | All three jobs completed without page retries. The synthetic test checked every physical page number and inventory line. Short inventory pages have much less text than the article. |

### Compare the two profiles

Choose a PDF with at least 14 pages, use the same input for both runs and keep driver, power profile and other GPU workloads fixed. Record the machine and runtime separately on a 495.

```bash
set -e
for w in 4 8; do
    ./ocr.sh "$HOME/docs/test.pdf" --first-page 1 --pages 14 --workers "$w" --queues 4 \
        --batch-pages 128 --record-hashes --out "$HOME/ocr-14-w$w"
    sha256sum "$HOME/ocr-14-w$w/ocr.txt"
done
```

To reproduce the separate long-document check, use the included generator. It checks page order and the item quantities across the batch boundary.

```bash
.venv/bin/python3 -IB samples/check_long.py "$HOME/ocr-test-210" --workers 4
```

## Limitations and troubleshooting

- **Memory counters.** On native Linux, `*.memory.csv` includes available device-wide VRAM and GTT readings per AMD DRM card. They include other applications. Missing fields are unavailable. The compatibility flag `--gpu-budget-gib` only selects a worker build. No hard cap or WDDM stop threshold is enforced on Linux.
- **Slow startup in WSL.** Keep the runtime, models and jobs on the Linux filesystem. The launcher reads the model files to verify their identity before and after processing. A separate smoke test with model files on a Windows-mounted drive took substantially longer. Its timing is excluded from the table.
- **Quality.** Review IDs, dates, amounts and table cells against a labelled sample. Inspect blank pages, dense pages, the last line of each page and both sides of batch boundaries. Check `ended` and `status` in the batch logs.
- **Installation.** If the loader cannot resolve a library, check the host driver and `./check.sh`. Use the matching ROCm dependencies, keep the shared-library links intact and avoid copying a Windows directory into a Linux deployment.
- **Rebuilding.** Follow `source/README.md` in a separate copy after installing the prebuilt version. The Linux source directory includes both worker entry points, the consolidated llama.cpp patch and a CMake build script. The release manifest verifies the original binaries. Preserve the original archive and use a new job directory for a rebuilt engine.

[Back to Ryzen AI Max+ 395](../README.md)
