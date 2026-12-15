# ROCmAtlas

Practical deployment and optimization methods for AI workloads on AMD ROCm,
organized across **Instinct**, **Radeon**, and **Ryzen**. English is the default
language.

## Explore by product line

| Product line | Contents |
| --- | --- |
| [Instinct](Instinct/README.md) | Data-center accelerator deployment and optimization |
| [Radeon](Radeon/README.md) | Discrete Radeon GPU deployment and optimization |
| [Ryzen](Ryzen/README.md) | Ryzen systems and integrated Radeon GPU deployment |

Each method provides a deployment document and a result CSV inside its product
line. Available guides include GLM-5.2-FP8 and DeepSeek-V4.1-Flash-1017 on MI308X,
MiniMax-H3 on R9600D, and Qwen3.8-27B and Unlimited-OCR 2 on Ryzen AI Max+ 395.
Each guide records the test environment, measurement dates and workload settings.
New submissions follow the [benchmark results format](BENCHMARK_RESULTS_FORMAT.md).

## Deployment updates

Dates below record when methods were added to the repository. Measurement dates
are documented with the results.

| Added on | Platform | Deployment method |
| --- | --- | --- |
| 2026-12-15 | Ryzen / AI Max+ 395 | [Unlimited-OCR 2 on Ubuntu 24.04 with HIP and a 210-page functional test in WSL2](Ryzen/AI-Max-Plus-395/unlimited-ocr-2/ubuntu-hip.md) |
| 2026-12-15 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1214 and 1017 with one vLLM image](Instinct/MI308X/dsv4.1-flash-1214/vllm.md) |
| 2026-12-15 | Ryzen / AI Max+ 395 | [Unlimited-OCR 2 on Windows with llama.cpp HIP, four or eight workers and page checkpoints](Ryzen/AI-Max-Plus-395/unlimited-ocr-2/windows-hip.md) |
| 2026-12-14 | Ryzen / AI Max+ 395 | [Qwen3.8-27B with Gufo and DFlash2 on Radeon 8060S, C4 and C8](Ryzen/AI-Max-Plus-395/qwen3.8-27b/gufo.md) |
| 2026-12-09 | Instinct / MI308X | [Qwen3.8-Flash-Next-FP8 with native ATOM and a 1K–1M benchmark matrix](Instinct/MI308X/qwen3.8-flash-next-fp8/native-atom.md) |
| 2026-12-09 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1017: 1M-context full vLLM service and measured optimization](Instinct/MI308X/dsv4.1-flash-1017/vllm.md#start-the-complete-service) |
| 2026-12-08 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1017: image input, DSpark and tool calls](Instinct/MI308X/dsv4.1-flash-1017/vllm.md) |
| 2026-12-08 | Radeon / R9600D | [MiniMax-H3: MES pipe 1 TLB invalidation and G16 false stop](Radeon/R9600D/troubleshooting/mes-pipe1/mes-pipe1-tlb-completion.md) |
| 2026-12-04 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1017: vLLM TP4 measurements and Mono A/B](Instinct/MI308X/dsv4.1-flash-1017/vllm.md) |
| 2026-11-13 | Radeon / R9600D | [MiniMax-H3: LightX2V, 2/4/8/16 GPUs](Radeon/R9600D/minimax-h3/lightx2v.md) |
| 2026-11-12 | Instinct / MI308X | [GLM-5.2-FP8: Native ATOM, FP8 TP8](Instinct/MI308X/glm-5.2/native-atom.md) |
| 2026-11-12 | Instinct / MI308X | [GLM-5.2-FP8: vLLM with ATOM plugin, FP8 TP8](Instinct/MI308X/glm-5.2/vllm-atom.md) |

## Layout

```text
ROCmAtlas/
├── README.md
├── BENCHMARK_RESULTS_FORMAT.md
├── CONTRIBUTING.md
├── LICENSE
├── Instinct/
│   ├── README.md
│   ├── _template.md
│   └── MI308X/
│       ├── README.md
│       ├── dsv4.1-flash-1017/
│       │   ├── vllm.md
│       │   └── vllm-results.csv
│       ├── dsv4.1-flash-1214/
│       │   ├── vllm.md
│       │   └── vllm-results.csv
│       ├── glm-5.2/
│       │   ├── native-atom.md
│       │   ├── native-atom-results.csv
│       │   ├── vllm-atom.md
│       │   └── vllm-atom-results.csv
│       ├── qwen3.8-flash-next-fp8/
│       │   ├── native-atom.md
│       │   └── native-atom-results.csv
│       └── qwen4-35b-a3b-fp8/
│           ├── vllm.md
│           └── vllm-results.csv
├── Radeon/
│   ├── README.md
│   ├── _template.md
│   └── R9600D/
│       ├── README.md
│       ├── minimax-h3/
│       │   ├── lightx2v.md
│       │   └── lightx2v-results.csv
│       └── troubleshooting/
│           └── mes-pipe1/
│               ├── mes-pipe1-tlb-completion.md
│               └── mes-pipe1-tlb-completion-results.csv
└── Ryzen/
    ├── README.md
    ├── _template.md
    └── AI-Max-Plus-395/
        ├── README.md
        ├── qwen3.8-27b/
        │   ├── gufo.md
        │   └── gufo-results.csv
        └── unlimited-ocr-2/
            ├── Readme_CN.md
            ├── ubuntu-hip.md
            ├── ubuntu-hip-results.csv
            ├── windows-hip.md
            └── windows-hip-results.csv
```

Hardware directories group all models deployed on that hardware.
[Instinct/MI308X/](Instinct/MI308X/), [Radeon/R9600D/](Radeon/R9600D/) and
[Ryzen/AI-Max-Plus-395/](Ryzen/AI-Max-Plus-395/) each provide a hardware index
with model directories underneath. Other models belong
alongside `glm-5.2/` or `minimax-h3/` inside the corresponding hardware directory.
Each model directory contains its deployment methods and result CSVs.

## Add a deployment

Start with your product line's template and follow [CONTRIBUTING.md](CONTRIBUTING.md).
Keep the guide and result CSV directly under `<product-line>/<hardware>/<model>/`.
Use extra files or directories only when the deployment needs them. Update the
product-line index and add a dated entry to the brief above, newest first.

Keep raw logs, intermediate tests, source snapshots, model weights and container
archives outside the repository. Include useful version pins, source references
and measurement conditions in the deployment document.

## License

Repository-authored material is licensed under the [MIT License](LICENSE).
Referenced models, datasets, dependencies and images retain their respective licenses.
