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

All deployment and optimization material lives inside its product-line directory.
Open Instinct, Radeon, or Ryzen to find that line's procedures, configurations,
scripts, container assets, results, and troubleshooting.

The first model archive is [GLM-5.2-FP8 on MI308X](Instinct/mi308x/glm-5.2/README.md),
with separate native ATOM and vLLM + ATOM plugin deployment records, complete
recoverable test artifacts, and documented failures. The results are historical;
the 2026-11-12 ingestion did not run new GPU tests.

Each product line also contains its own copyable template. A directory's
existence does not imply support for every device, model, runtime, or precision
in that line.

## Deployment updates

Dates below record when deployment methods were added to this repository.
Measurement dates and validation limits are documented in each recipe.

| Added on | Platform | Deployment method and materials |
| --- | --- | --- |
| 2026-11-12 | Instinct / MI308X | [GLM-5.2-FP8: Native ATOM, FP8 TP8](Instinct/mi308x/glm-5.2/native-atom-fp8-tp8/README.md) — deployment guide, full recoverable benchmark results, raw logs, and long-context attempts. |
| 2026-11-12 | Instinct / MI308X | [GLM-5.2-FP8: vLLM with ATOM plugin, FP8 TP8](Instinct/mi308x/glm-5.2/vllm-atom-fp8-tp8/README.md) — historical deployment configurations, partial benchmark suite, and optimization records. |

## Repository layout

```text
ROCmAtlas/
├── README.md
├── CONTRIBUTING.md
├── LICENSE
├── Instinct/
│   ├── README.md
│   ├── _template/
│   └── mi308x/glm-5.2/        # First model: deployment and test archive
├── Radeon/
│   ├── README.md
│   └── _template/
└── Ryzen/
    ├── README.md
    └── _template/
```

Within each product line, add actual recipes at:

```text
<product-line>/<hardware>/<model>/<recipe>/
├── README.md                  # Deployment, optimization, and troubleshooting
├── scripts/
├── configs/
├── docker/
└── results/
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
2. Copy the template inside your product line:
   [Instinct](Instinct/_template/README.md),
   [Radeon](Radeon/_template/README.md), or
   [Ryzen](Ryzen/_template/README.md).
3. Fill in the documentation and add only the artifacts the recipe needs.
4. Add a row to the corresponding product-line index.
5. Add a dated entry to [Deployment updates](#deployment-updates), linking the
   new method and summarizing the materials added. Keep the newest entries first.

Keep product-line-wide preparation and reusable guidance inside that same product
line, with explicit compatibility notes. Keep model weights, container archives,
and large raw traces outside Git; document their locations, versions, and
checksums instead.

## License

Repository-authored material is licensed under the [MIT License](LICENSE).
Referenced models, datasets, dependencies, and images retain their respective
licenses.
