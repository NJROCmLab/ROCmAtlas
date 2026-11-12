# ROCmAtlas Repository Structure

## Intent

Store practical, reproducible optimization and deployment methods for AI
workloads on AMD platforms. English is the default documentation language.

## Structure

- `Instinct/`, `Radeon/`, and `Ryzen/` are the three primary entry points.
- Add actual recipes under `<product-line>/<hardware>/<model>/<recipe>/`.
- `common/` holds material shared across recipes.
- `templates/deployment/` provides a copyable recipe with documentation,
  scripts, configurations, container assets, and results directories.
- The root README and product-line READMEs provide navigation and recipe indexes.
- `CONTRIBUTING.md` explains naming, adding recipes, and evidence requirements.

## Approach

Use hardware-first organization, as requested. A model-first layout would split
the three product lines across the repository; a framework-first layout would
make hardware-specific deployment methods harder to find. Framework, precision,
and scenario differences belong in recipe names and metadata.

## Constraints

Preserve the existing license and ignore rules. Do not populate invented model
recipes or benchmark results. Create hardware and model directories when actual
recipes are added. Separate historical evidence from measurements reproduced on
the current host, and record exact hardware, software, model, precision, and
scenario boundaries. This initialization runs no GPU workloads.

## Approval and Implementation Choices

The user approved initialization of the previously proposed structure and
requested English by default on 2026-11-12. Markdown navigation and directory
README files are implementation choices. No documentation framework, package
dependencies, or automated deployment is needed.
