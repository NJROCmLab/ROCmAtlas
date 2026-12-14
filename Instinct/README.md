# Instinct

Deployment and optimization methods for AMD Instinct accelerators.
Record the exact accelerator SKU, device count, memory and topology in each method.

## Hardware

Choose an accelerator first, then a model inside its directory.

| Hardware | Published models |
| --- | --- |
| [MI308X](MI308X/) | [GLM-5.2-FP8](MI308X/glm-5.2/); [DeepSeek-V4.1-Flash-1017](MI308X/dsv4.1-flash-1017/); [DeepSeek-V4.1-Flash-1214](MI308X/dsv4.1-flash-1214/); [Qwen4-35B-A3B-FP8](MI308X/qwen4-35b-a3b-fp8/); [Qwen3.8-Flash-Next-FP8](MI308X/qwen3.8-flash-next-fp8/) |

## Add a deployment

Keep each method's `.md` guide and result CSV directly in
`Instinct/<hardware>/<model>/`. Use the [deployment template](_template.md)
and follow the [contribution guide](../CONTRIBUTING.md). Create subdirectories
only when actual supporting files need them.

[Back to ROCmAtlas](../README.md)
