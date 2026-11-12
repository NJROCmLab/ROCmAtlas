# ROCmAtlas Repository Structure

## Intent

Store practical, reproducible optimization and deployment methods for AI
workloads on AMD platforms. English is the default documentation language.

## Structure

- `Instinct/`, `Radeon/`, and `Ryzen/` are the three primary entry points.
- Add actual recipes under `<product-line>/<hardware>/<model>/<recipe>/`.
- All deployment and optimization material stays within its product line,
  including environment preparation and material shared by that line's recipes.
- Each product line's `_template/` provides a copyable recipe with documentation,
  scripts, configurations, container assets, and results directories. There are
  no root-level deployment template or common-material directories.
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

The user subsequently clarified that deployment material belongs directly under
the three product lines. Templates and reusable guidance follow that ownership;
only repository-wide navigation and contribution rules remain at the root.
