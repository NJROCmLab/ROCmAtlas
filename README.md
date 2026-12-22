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
line. Each guide records the test environment, measurement dates and workload settings.
New submissions follow the [benchmark results format](BENCHMARK_RESULTS_FORMAT.md).

## Deployment updates

Dates below record when methods were added to the repository. Measurement dates
are documented with the results.

| Added on | Platform | Deployment method |
| --- | --- | --- |
| 2026-12-22 | Instinct / MI308X | [GLM-5.3-Flash — Native ATOM on MI308X](Instinct/MI308X/glm-5.3-flash/native-atom.md) |
| 2026-12-22 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1017 — vLLM stable TopK on MI308X](Instinct/MI308X/dsv4.1-flash-1017/vllm-stable-topk.md) |
| 2026-12-18 | Instinct / MI308X | [GLM-5.3 — Native ATOM on MI308X](Instinct/MI308X/glm-5.3/native-atom.md) |
| 2026-12-17 | Instinct / MI308X | [Kimi-K3.1-Pro — vLLM on MI308X](Instinct/MI308X/kimi-k3.1-pro/vllm.md) |
| 2026-12-15 | Ryzen / AI Max+ 395 | [Unlimited-OCR 2 on Ubuntu 24.04 with HIP and a 210-page functional test in WSL2](Ryzen/AI-Max-Plus-395/unlimited-ocr-2/ubuntu-hip.md) |
| 2026-12-15 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1214 and 1017 with one vLLM image](Instinct/MI308X/dsv4.1-flash-1214/vllm.md) |
| 2026-12-15 | Ryzen / AI Max+ 395 | [Unlimited-OCR 2 on Windows with llama.cpp HIP, four or eight workers and page checkpoints](Ryzen/AI-Max-Plus-395/unlimited-ocr-2/windows-hip.md) |
| 2026-12-14 | Ryzen / AI Max+ 395 | [Qwen3.8-27B with Gufo and DFlash2 on Radeon 8060S, C4 and C8](Ryzen/AI-Max-Plus-395/qwen3.8-27b/gufo.md) |
| 2026-12-09 | Instinct / MI308X | [Qwen3.8-Flash-Next-FP8 with native ATOM and a 1K–1M benchmark matrix](Instinct/MI308X/qwen3.8-flash-next-fp8/native-atom.md) |
| 2026-12-09 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1017: 1M-context full vLLM service and measured optimization](Instinct/MI308X/dsv4.1-flash-1017/vllm.md#start-the-complete-service) |
| 2026-12-08 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1017: image input, DSpark and tool calls](Instinct/MI308X/dsv4.1-flash-1017/vllm.md) |
| 2026-12-08 | Radeon / R9600D | [MiniMax-H3: MES pipe 1 TLB invalidation and G16 false stop](Radeon/R9600D/troubleshooting/mes-pipe1/mes-pipe1-tlb-completion.md) |
| 2026-12-08 | Instinct / MI308X | [Qwen4-35B-A3B-FP8 — vLLM on MI308X](Instinct/MI308X/qwen4-35b-a3b-fp8/vllm.md) |
| 2026-12-04 | Instinct / MI308X | [DeepSeek-V4.1-Flash-1017: vLLM TP4 measurements and Mono A/B](Instinct/MI308X/dsv4.1-flash-1017/vllm.md) |
| 2026-11-13 | Radeon / R9600D | [MiniMax-H3: LightX2V, 2/4/8/16 GPUs](Radeon/R9600D/minimax-h3/lightx2v.md) |
| 2026-11-12 | Instinct / MI308X | [GLM-5.2-FP8: Native ATOM, FP8 TP8](Instinct/MI308X/glm-5.2/native-atom.md) |
| 2026-11-12 | Instinct / MI308X | [GLM-5.2-FP8: vLLM with ATOM plugin, FP8 TP8](Instinct/MI308X/glm-5.2/vllm-atom.md) |

## Layout

| Product line | Hardware | Models |
| --- | --- | --- |
| Instinct | [MI308X](Instinct/MI308X/README.md) | [GLM-5.2-FP8](Instinct/MI308X/glm-5.2/) · [DeepSeek-V4.1-Flash-1017](Instinct/MI308X/dsv4.1-flash-1017/) · [DeepSeek-V4.1-Flash-1214](Instinct/MI308X/dsv4.1-flash-1214/) · [Qwen4-35B-A3B-FP8](Instinct/MI308X/qwen4-35b-a3b-fp8/) · [Qwen3.8-Flash-Next-FP8](Instinct/MI308X/qwen3.8-flash-next-fp8/) · [Kimi-K3.1-Pro](Instinct/MI308X/kimi-k3.1-pro/) · [GLM-5.3](Instinct/MI308X/glm-5.3/) · [GLM-5.3-Flash](Instinct/MI308X/glm-5.3-flash/) |
| Radeon | [R9600D](Radeon/R9600D/README.md) | [MiniMax-H3](Radeon/R9600D/minimax-h3/) |
| Ryzen | [Ryzen AI Max+ 395](Ryzen/AI-Max-Plus-395/README.md) | [Qwen3.8-27B](Ryzen/AI-Max-Plus-395/qwen3.8-27b/) · [Unlimited-OCR 2](Ryzen/AI-Max-Plus-395/unlimited-ocr-2/) |

## Add a deployment

Start with your product line's template and follow [CONTRIBUTING.md](CONTRIBUTING.md).
Keep the guide and result CSV directly under `<product-line>/<hardware>/<model>/`.
Stage the files and run `python3 .github/scripts/update_readmes.py` to update
the indexes. See the [navigation guide](CONTRIBUTING.md#update-navigation).

Keep raw logs, intermediate tests, source snapshots, model weights and container
archives outside the repository. Include useful version pins, source references
and measurement conditions in the deployment document.

## License

Repository-authored material is licensed under the [MIT License](LICENSE).
Referenced models, datasets, dependencies and images retain their respective licenses.
