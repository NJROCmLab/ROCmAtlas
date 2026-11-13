# Instinct

Deployment and optimization methods for AMD Instinct accelerators.
Record the exact accelerator SKU, device count, memory and topology in each method.

## Deployments

Group deployments by accelerator SKU, then by model. Each model has its own
directory under the hardware directory; multiple methods share that model directory.

### MI308X

`mi308x/` is the shared hardware directory for all MI308X models. Add each new
model alongside `mi308x/glm-5.2/`. The table lists currently published methods.

| Model | Deployment method | Results |
| --- | --- | --- |
| GLM-5.2-FP8 | [Native ATOM FP8 TP8](mi308x/glm-5.2/native-atom.md) | [CSV](mi308x/glm-5.2/native-atom-results.csv): selected baseline matrix and two final-image checks |
| GLM-5.2-FP8 | [vLLM + ATOM plugin](mi308x/glm-5.2/vllm-atom.md) | [CSV](mi308x/glm-5.2/vllm-atom-results.csv): available earlier partial matrix |

## Add a deployment

Keep each method's `.md` guide and result CSV directly in
`Instinct/<hardware>/<model>/`. Use the [deployment template](_template.md)
and follow the [contribution guide](../CONTRIBUTING.md). Create subdirectories
only when actual supporting files need them.

[Back to ROCmAtlas](../README.md)
