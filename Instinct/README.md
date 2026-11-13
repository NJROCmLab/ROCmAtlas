# Instinct

Deployment and optimization methods for AMD Instinct accelerators.
Record the exact accelerator SKU, device count, memory and topology in each method.

## Deployments

| Hardware | Model | Deployment method | Results |
| --- | --- | --- | --- |
| MI308X x8 | GLM-5.2-FP8 | [Native ATOM FP8 TP8](mi308x/glm-5.2/native-atom.md) | [CSV](mi308x/glm-5.2/native-atom-results.csv): selected baseline matrix and two final-image checks |
| MI308X workspace | GLM-5.2-FP8 | [vLLM + ATOM plugin](mi308x/glm-5.2/vllm-atom.md) | [CSV](mi308x/glm-5.2/vllm-atom-results.csv): available earlier partial matrix |

## Add a deployment

Keep each method's `.md` guide and result CSV directly in
`Instinct/<hardware>/<model>/`. Use the [deployment template](_template.md)
and follow the [contribution guide](../CONTRIBUTING.md). Create subdirectories
only when actual supporting files need them.

[Back to ROCmAtlas](../README.md)
