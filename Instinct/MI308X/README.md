# MI308X

Deployment and optimization methods for AMD Instinct MI308X. Each model has a
separate directory directly under `Instinct/MI308X/`.

## Models

| Model | Deployment method | Results |
| --- | --- | --- |
| [GLM-5.2-FP8](glm-5.2/) | [Native ATOM · FP8 · TP8 · MTP3](glm-5.2/native-atom.md) | [CSV](glm-5.2/native-atom-results.csv): 56-point performance matrix |
| [GLM-5.2-FP8](glm-5.2/) | [vLLM + ATOM plugin · FP8 · TP8 · MTP3](glm-5.2/vllm-atom.md) | [CSV](glm-5.2/vllm-atom-results.csv): 21-point performance results |
| [DeepSeek-V4.1-Flash-1017](dsv4.1-flash-1017/) | [Native ATOM · FP4/FP8 · TP4 · DSpark23](dsv4.1-flash-1017/native-atom-short.md) | Short requests; [CSV](dsv4.1-flash-1017/native-atom-short-results.csv) |
| [DeepSeek-V4.1-Flash-1017](dsv4.1-flash-1017/) | [Native ATOM · FP4/FP8 · TP4 · DSpark2](dsv4.1-flash-1017/native-atom-long4.md) | Long requests; 4 GPUs; [CSV](dsv4.1-flash-1017/native-atom-long4-results.csv) |
| [DeepSeek-V4.1-Flash-1017](dsv4.1-flash-1017/) | [Native ATOM · FP4/FP8 · 2 × TP4 · DSpark2](dsv4.1-flash-1017/native-atom-long8.md) | Long requests; 8 GPUs; [CSV](dsv4.1-flash-1017/native-atom-long8-results.csv) |
| [DeepSeek-V4.1-Flash-1017](dsv4.1-flash-1017/) | [vLLM · FP4/FP8 weights · TP4 · DSpark 5/3/1](dsv4.1-flash-1017/vllm.md) | [CSV](dsv4.1-flash-1017/vllm-results.csv): 15-point performance matrix |
| [Qwen4-35B-A3B-FP8](qwen4-35b-a3b-fp8/) | [vLLM · FP8 · TP1 · MTP1](qwen4-35b-a3b-fp8/vllm.md) | [CSV](qwen4-35b-a3b-fp8/vllm-results.csv): three-round native benchmark results without prefix caching, including 1M C1, C4 and C8 |
| [Qwen3.8-Flash-Next-FP8](qwen3.8-flash-next-fp8/) | [Native ATOM · FP8 · TP2/EP2 · MTP3](qwen3.8-flash-next-fp8/native-atom.md) | [CSV](qwen3.8-flash-next-fp8/native-atom-results.csv) with 23 points from 1K to 1M tokens |

Add other MI308X models alongside `glm-5.2/`. Keep deployment guides and result
CSVs inside the corresponding model directory.

[Back to Instinct](../README.md)
