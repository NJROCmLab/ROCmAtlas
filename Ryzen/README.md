# Ryzen

Optimization and deployment recipes for AMD Ryzen systems, including integrated
Radeon GPU workloads and shared-memory configurations.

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
Ryzen/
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
exact processor SKU, integrated GPU and architecture, system RAM, firmware
settings, UMA/GTT configuration where applicable, operating system, ROCm version,
and framework revision. Identify the actual execution device: CPU, integrated
GPU, or another accelerator. NPU procedures need their own runtime and evidence;
ROCm GPU validation does not establish NPU compatibility.

## Recipe index

No recipes have been added yet.

| Hardware | Model | Recipe | Framework / version | Precision | Scenario | Status | Last verified |
| --- | --- | --- | --- | --- | --- | --- | --- |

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
