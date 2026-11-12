# Radeon

Optimization and deployment recipes for discrete AMD Radeon GPUs.

## Layout

```text
Radeon/<hardware>/<model>/<recipe>/
```

Create hardware and model directories when a real recipe is added. Record the
exact GPU SKU, architecture, VRAM capacity, device count, host configuration,
operating system, ROCm version, and framework revision. Any hardware-specific
patches, build options, or workarounds belong in the recipe.

## Recipe index

No recipes have been added yet.

| Hardware | Model | Recipe | Framework / version | Precision | Scenario | Status | Last verified |
| --- | --- | --- | --- | --- | --- | --- | --- |

For `Status`, use `Draft`, `Historically validated`, or `Reproduced`, with evidence
and dates in the recipe. `Reproduced` means the documented procedure was run on
the explicitly recorded host and date. Use `Not verified` in the `Last verified` column for an untested draft.

Start with the [deployment template](../templates/deployment/README.md) and follow
the [contribution guide](../CONTRIBUTING.md).

[Back to ROCmAtlas](../README.md)
