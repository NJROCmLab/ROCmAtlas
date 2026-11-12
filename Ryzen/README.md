# Ryzen

Optimization and deployment recipes for AMD Ryzen systems, including integrated
Radeon GPU workloads and shared-memory configurations.

## Layout

```text
Ryzen/<hardware>/<model>/<recipe>/
```

Create hardware and model directories when a real recipe is added. Record the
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

Start with the [deployment template](../templates/deployment/README.md) and follow
the [contribution guide](../CONTRIBUTING.md).

[Back to ROCmAtlas](../README.md)
