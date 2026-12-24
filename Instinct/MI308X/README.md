# MI308X

Deployment and optimization methods for AMD Instinct MI308X. Each model has a
separate directory directly under `Instinct/MI308X/`.

## Models

| Model | Deployment method | Results |
| --- | --- | --- |
| [GLM-5.2-FP8](glm-5.2/) | [Native ATOM · FP8 · TP8 · MTP3](glm-5.2/native-atom.md) | [CSV](glm-5.2/native-atom-results.csv): 56-point performance matrix |
| [GLM-5.2-FP8](glm-5.2/) | [vLLM + ATOM plugin · FP8 · TP8 · MTP3](glm-5.2/vllm-atom.md) | [CSV](glm-5.2/vllm-atom-results.csv): 21-point performance results |
| [DeepSeek-V4.1-Flash-1017](dsv4.1-flash-1017/) | [vLLM · FP4/FP8 weights · TP4 · DSpark 5/3/1](dsv4.1-flash-1017/vllm.md) | [CSV](dsv4.1-flash-1017/vllm-results.csv): 15-point performance matrix |
| [DeepSeek-V4.1-Flash-1214](dsv4.1-flash-1214/) | [vLLM · FP4/FP8 weights · TP4 or TP8 · DSpark 3/3/1/1](dsv4.1-flash-1214/vllm.md) | [CSV](dsv4.1-flash-1214/vllm-results.csv): ShareGPT 1K/1K at C1, C16 and C64 |
| [Qwen4-35B-A3B-FP8](qwen4-35b-a3b-fp8/) | [vLLM · FP8 · TP1 · MTP1](qwen4-35b-a3b-fp8/vllm.md) | [CSV](qwen4-35b-a3b-fp8/vllm-results.csv): three-round native benchmark results without prefix caching, including 1M C1, C4 and C8 |
| [Qwen3.8-Flash-Next-FP8](qwen3.8-flash-next-fp8/) | [Native ATOM · FP8 · TP2/EP2 · MTP3](qwen3.8-flash-next-fp8/native-atom.md) | [CSV](qwen3.8-flash-next-fp8/native-atom-results.csv) with 23 points from 1K to 1M tokens |
| [Kimi-K3.1-Pro](kimi-k3.1-pro/) | [vLLM · TP8 × PP2 · DSpark 3](kimi-k3.1-pro/vllm.md) | [CSV](kimi-k3.1-pro/vllm-results.csv) · 1K/1K at C16, two warm runs |
| [GLM-5.3](glm-5.3/) | [Native ATOM · FP8 · TP8 · MTP3](glm-5.3/native-atom.md) | [CSV](glm-5.3/native-atom-results.csv) |
| [GLM-5.3-Flash](glm-5.3-flash/) | [Native ATOM · FP8 · TP8 · MTP3](glm-5.3-flash/native-atom.md) | [CSV](glm-5.3-flash/native-atom-results.csv) |
| [DeepSeek-V4.1-Flash-1017](dsv4.1-flash-1017/) | [vLLM · FP4/FP8 weights · TP4 · DSpark 5/3/1 · stable TopK](dsv4.1-flash-1017/vllm-stable-topk.md) | [CSV](dsv4.1-flash-1017/vllm-stable-topk-results.csv): eight official C1/C8 points from 1K to 1M |

Add other MI308X models alongside `glm-5.2/`. Keep deployment guides and result
CSVs inside the corresponding model directory.

[Back to Instinct](../README.md)
