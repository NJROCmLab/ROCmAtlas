# MI308X

Deployment and optimization methods for AMD Instinct MI308X. Each model has a
separate directory directly under `Instinct/MI308X/`.

## Models

| Model | Deployment method | Results |
| --- | --- | --- |
| [GLM-5.2-FP8](glm-5.2/) | [Native ATOM FP8 TP8](glm-5.2/native-atom.md) | [CSV](glm-5.2/native-atom-results.csv): selected baseline matrix and two later-image checks |
| [GLM-5.2-FP8](glm-5.2/) | [vLLM + ATOM plugin](glm-5.2/vllm-atom.md) | [CSV](glm-5.2/vllm-atom-results.csv): available earlier partial matrix |

Add other MI308X models alongside `glm-5.2/`. Keep deployment guides and result
CSVs inside the corresponding model directory.

[Back to Instinct](../README.md)
