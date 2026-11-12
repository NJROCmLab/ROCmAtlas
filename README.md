# ROCmAtlas

Practical optimization and deployment recipes for AI workloads on AMD ROCm,
organized across **Instinct**, **Radeon**, and **Ryzen**.

This repository collects deployment procedures, tuning notes, reproducible
configurations, container builds, benchmark evidence, and troubleshooting from
hands-on work. English is the default language.

## Explore by product line

| Product line | Contents | Recipe index |
| --- | --- | --- |
| Instinct | Data-center accelerator deployment, serving, and multi-GPU optimization | [Instinct](Instinct/README.md) |
| Radeon | Discrete Radeon GPU deployment and hardware-specific optimization | [Radeon](Radeon/README.md) |
| Ryzen | Ryzen systems, including integrated Radeon GPU and shared-memory deployment | [Ryzen](Ryzen/README.md) |

No model recipes have been published yet. Each product-line index will list
actual recipes as they are added. A directory's existence does not imply support
for every device, model, runtime, or precision in that product line.

## Repository layout

```text
ROCmAtlas/
├── README.md
├── CONTRIBUTING.md
├── LICENSE
├── Instinct/
│   └── README.md
├── Radeon/
│   └── README.md
├── Ryzen/
│   └── README.md
├── common/
│   └── README.md
├── templates/
│   └── deployment/
│       ├── README.md
│       ├── scripts/
│       ├── configs/
│       ├── docker/
│       └── results/
└── docs/
    └── superpowers/           # Repository design and implementation notes
```

Recipes use the following path once actual content is available:

```text
<product-line>/<hardware>/<model>/<recipe>/
```

Keep the product-line names as shown. Use lowercase, hyphen-separated names for
hardware, model, and recipe directories. A recipe name should distinguish its
framework, precision, or deployment scenario when needed.

## What a recipe records

- Exact hardware, memory capacity, device count, topology, and operating system.
- ROCm, driver, framework, container, and relevant dependency versions or revisions.
- Model identity and revision, weight format, precision, and workload scenario.
- Preparation, build, launch, correctness checks, and benchmark commands.
- Baseline settings, optimization changes, final configuration, and measured results.
- Limitations, troubleshooting, evidence provenance, and validation date.

Performance claims apply to the recorded configuration and test conditions.
Historical measurements and results reproduced on a current host must be labeled
separately. Compatibility must be verified for each recipe.

## Add a recipe

1. Read the [contribution guide](CONTRIBUTING.md).
2. Copy the [deployment template](templates/deployment/README.md) into the relevant
   hardware/model/recipe path.
3. Fill in the documentation and add only the artifacts the recipe needs.
4. Add a row to the corresponding product-line index.

Store broadly reusable guidance in [common](common/README.md), with explicit
compatibility notes. Keep model weights, container archives, and large raw traces
outside Git; document their locations, versions, and checksums instead.

## License

Repository-authored material is licensed under the [MIT License](LICENSE).
Referenced models, datasets, dependencies, and images retain their respective
licenses.
