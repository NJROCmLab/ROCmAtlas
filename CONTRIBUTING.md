# Contributing to ROCmAtlas

Use English for documentation, comments, and navigation.

## Choose a location

Use `<product-line>/<hardware>/<model>/<recipe>/`, where the product line is
`Instinct`, `Radeon`, or `Ryzen`. Use lowercase, hyphen-separated directory names
below that level. Identify the exact hardware SKU rather than only the GPU
architecture. Distinguish framework, precision, or scenario in the recipe name
when multiple methods exist for the same model.

For an APU system, use the Ryzen line and document the integrated GPU. For a
discrete Radeon GPU, use the Radeon line and record the host CPU in the recipe.
Record which execution device is used; ROCm GPU results do not establish NPU
support or performance.

## Start from the product-line template

Each product line owns its deployment material and template. Use
[Instinct/_template](Instinct/_template/README.md),
[Radeon/_template](Radeon/_template/README.md), or
[Ryzen/_template](Ryzen/_template/README.md) as appropriate.

Run from the repository root, replacing all angle-bracket placeholders:

```bash
product_line='Instinct'
recipe_dir="$product_line/<hardware>/<model>/<recipe>"
mkdir -p "$(dirname "$recipe_dir")"
cp -R "$product_line/_template" "$recipe_dir"
```

Choose a destination that does not exist yet so the copy does not nest the
template inside an existing directory. Replace the template instructions with the
actual procedure. Keep `README.md` and the artifact directories needed by the
recipe; remove unused directories. Replace artifact-directory guidance with
recipe-specific content where useful.

Add a hardware-level or model-level README when it helps navigation. Add the
recipe to the appropriate product-line README using a relative link and the
existing table columns. Link the full hardware directory name when helpful; an
index entry must always lead to the actual recipe.

Add a concise entry to the root README's [Deployment updates](README.md#deployment-updates)
with the repository addition date, platform, deployment method, and recipe link.
Keep the newest entries first; record benchmark measurement dates in the recipe.

## Make procedures reproducible

- Specify exact model revisions, precision, device count, and workload scenario.
- Pin software versions, image tags and digests, and source commits where available.
- Document environment variables, patches, build flags, and launch parameters.
- Provide commands for correctness validation before reporting performance.
- Include benchmark inputs, request counts, concurrency, lengths, warmup,
  repetitions, metric units, and the measurement date as applicable.
- Compare baseline and optimized runs under the same conditions; explain any
  differences and report unsuccessful or unsupported cases when relevant.
- Label historical evidence, current-host reproduction, and unmeasured proposals
  separately. Use `Not measured` for missing results.

Keep credentials and private host details out of committed artifacts. Reference
large artifacts by stable location and checksum. Raw logs are ignored by the
existing Git rules; retain concise evidence in Markdown, JSON, or CSV, or link
an external log artifact.

## Review before adding an index entry

Check relative links and command working directories. Ensure version and
hardware requirements match the evidence, scripts describe their prerequisites,
and the index status matches the recipe's actual verification status. A copied
template is a draft until its procedure has been validated on its stated system.

## Reusable material within a product line

Keep environment preparation, reusable utilities, and other material shared by
multiple recipes within the relevant product-line directory. Link it from that
line's README and the recipes that use it. Document supported environments and
retain each recipe's exact configuration and evidence.
