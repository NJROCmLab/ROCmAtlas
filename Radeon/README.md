# Radeon

Deployment and optimization methods for discrete AMD Radeon GPUs.
Record the exact GPU SKU, VRAM, device count and hardware-specific requirements.

## Deployments

| Hardware | Model / method | Results |
| --- | --- | --- |
| 8 × Radeon AI PRO R9600D | [MiniMax-H3: LightX2V, TP4 × SP2](r9600d/minimax-h3/lightx2v.md) | [Historical final case CSV](r9600d/minimax-h3/lightx2v-results.csv) |

## Add a deployment

Keep each method's `.md` guide and result CSV directly in
`Radeon/<hardware>/<model>/`. Use the [deployment template](_template.md)
and follow the [contribution guide](../CONTRIBUTING.md). Create subdirectories
only when actual supporting files need them.

[Back to ROCmAtlas](../README.md)
