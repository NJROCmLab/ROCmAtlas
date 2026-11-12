# Instinct

Optimization and deployment recipes for AMD Instinct accelerators.

## What belongs here

Keep this product line's deployment and optimization material in this directory:

- Hardware and environment preparation notes.
- Model installation, container builds, and launch procedures.
- Optimization scripts, baseline and tuned configurations.
- Correctness checks, benchmark evidence, and troubleshooting.

Each model recipe contains its own `README.md` and the `scripts/`, `configs/`,
`docker/`, and `results/` directories it needs. There is no separate root-level
location for deployment material.

## Layout

```text
Instinct/
├── README.md
├── _template/                 # Copyable template for this product line
└── <hardware>/<model>/<recipe>/
    ├── README.md              # Deployment and optimization procedure
    ├── scripts/
    ├── configs/
    ├── docker/
    └── results/
```

The hardware/model/recipe path above is illustrative; create it when adding a
real recipe. The `_template/` directory contains guidance, not a validated recipe. Record the
exact accelerator SKU, architecture, device count, memory per device, interconnect,
ROCm version, and framework revision in each recipe. Multi-GPU and multi-node
results must include topology and parallelism settings.

## Recipe index

The first model archive is [GLM-5.2-FP8 on MI308X](mi308x/glm-5.2/README.md).
Its native ATOM and vLLM + ATOM plugin methods have separate deployment and
result evidence. See the [hardware index](mi308x/README.md) for navigation.

| Hardware | Model | Recipe | Framework / version | Precision | Scenario | Status | Last verified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MI308X x8 | GLM-5.2-FP8 | [Native ATOM](mi308x/glm-5.2/native-atom-fp8-tp8/README.md) | Native ATOM / retained patched 2026-08-28 image | FP8 weights, FP8 KV, MTP3 | Serving and long-context attempts | Historically validated; limits documented | 2026-09-21 evidence; inspected 2026-11-12 |
| MI308X x8 workspace | GLM-5.2-FP8 | [vLLM + ATOM plugin](mi308x/glm-5.2/vllm-atom-fp8-tp8/README.md) | vLLM 0.22.1.dev0+g0b3ba88f1.d20260711 | FP8 / BF16 compute; per-run KV and MTP settings | Serving and early deployment experiments | Historical evidence; partial suite | July–August 2026 evidence; inspected 2026-11-12 |

For `Status`, use `Draft`, `Historically validated`, or `Reproduced`, with evidence
and dates in the recipe. `Reproduced` means the documented procedure was run on
the explicitly recorded host and date. Use `Not verified` in the `Last verified` column for an untested draft.

## Add a recipe here

Copy the [local deployment template](_template/README.md) into a new recipe
path. From this product-line directory, replace all angle-bracket placeholders:

```bash
recipe_dir='<hardware>/<model>/<recipe>'
mkdir -p "$(dirname "$recipe_dir")"
cp -R _template "$recipe_dir"
```

Choose a destination that does not exist yet. Fill in the procedure and evidence,
remove unused artifact directories, and add a row to this index. Follow the
[contribution guide](../CONTRIBUTING.md) for naming and validation requirements.

[Back to ROCmAtlas](../README.md)
