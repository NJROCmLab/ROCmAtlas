# Ryzen

Deployment and optimization methods for AMD Ryzen systems and integrated Radeon GPUs.
Record the processor and execution device, RAM and UMA/GTT settings where applicable. GPU validation does not establish NPU support.

## Deployments

| Hardware | Execution device | Models |
| --- | --- | --- |
| [Ryzen AI Max+ 395](AI-Max-Plus-395/) | Radeon 8060S iGPU (gfx1151) | [Qwen3.8-27B](AI-Max-Plus-395/qwen3.8-27b/gufo.md); Unlimited-OCR 2 ([ubuntu-hip](AI-Max-Plus-395/unlimited-ocr-2/ubuntu-hip.md), [windows-hip](AI-Max-Plus-395/unlimited-ocr-2/windows-hip.md)) |

## Windows tools and troubleshooting

[Hyperloom with llama.cpp on Ryzen AI Max+ 395 and 495](AI-Max-Plus-395/troubleshooting/hyperloom-windows.md) covers device checks, GGUF validation, memory limits and optional WorkBuddy and CodeBuddy access. The integrated 495 path still needs a hardware run.

## Add a deployment

Keep each method's `.md` guide and result CSV directly in
`Ryzen/<hardware>/<model>/`. Use the [deployment template](_template.md)
and follow the [contribution guide](../CONTRIBUTING.md). Create subdirectories
only when actual supporting files need them.

[Back to ROCmAtlas](../README.md)
