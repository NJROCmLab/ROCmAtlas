# Ryzen AI Max+ 395

These measurements use the integrated Radeon 8060S (gfx1151) with 128 GB of shared system memory. They cover single-GPU inference. NPU inference was outside the test scope.

## Models

| Model | Deployment method | Results |
| --- | --- | --- |
| [Qwen3.8-27B](qwen3.8-27b/) | [Gufo 0.42.0 + WMMA3 · UD-Q4_K_XL · 1 iGPU · DFlash2 Q4_K_M, up to 7 neural draft tokens](qwen3.8-27b/gufo.md) | [CSV](qwen3.8-27b/gufo-results.csv) · C4 and C8, 5 runs each |
| [Unlimited-OCR 2](unlimited-ocr-2/) | [Ubuntu 24.04 · llama.cpp HIP · Q4_K_M · 1 iGPU · 4 or 8 workers](unlimited-ocr-2/ubuntu-hip.md) · [Chinese quick start](unlimited-ocr-2/Readme_CN.md#ubuntu-2404) | [CSV](unlimited-ocr-2/ubuntu-hip-results.csv) · WSL2, 14-page article and 210-page synthetic test |
| [Unlimited-OCR 2](unlimited-ocr-2/) | [Windows · llama.cpp HIP · Q4_K_M · 1 iGPU · 4 or 8 workers](unlimited-ocr-2/windows-hip.md) · [Chinese quick start](unlimited-ocr-2/Readme_CN.md#windows-11) | [CSV](unlimited-ocr-2/windows-hip-results.csv) · 210 pages per profile, 14 repeated source pages |

## Windows tools and troubleshooting

[Hyperloom with llama.cpp on Ryzen AI Max+ 395 and 495](troubleshooting/hyperloom-windows.md) covers device checks, GGUF validation, memory limits and optional WorkBuddy and CodeBuddy access. The integrated 495 path still needs a hardware run.

[Back to Ryzen](../README.md)
