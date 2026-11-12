# ROCmAtlas Structure Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this documentation-only plan.

**Goal:** Initialize an English repository for three AMD product lines and reusable deployment recipes.

**Architecture:** Product-line directories contain hardware/model/recipe paths.
Root and product-line indexes link to recipes; each product line owns a local
template defining the documentation and artifact layout. All deployment material
and reusable guidance stays inside its product line.

**Tech Stack:** Markdown and Git; no application code or dependencies.

**Spec:** [Repository structure design](../specs/2026-11-12-repository-structure-design.md)

## Global Constraints

- English is the default documentation language.
- Preserve the existing license and ignore rules.
- Do not populate invented model recipes or benchmark results.
- This initialization runs no GPU workloads.

## Review Focus

- All relative Markdown links resolve with case-sensitive paths.
- Empty indexes state that recipes have not been added.
- Each product-line template's copy instructions produce the documented layout.
- Software and precision compatibility is scoped per recipe, not promised globally.
- Results distinguish historical evidence from current-host reproduction.

## Task 1: Create and verify the repository skeleton

**Files:** `README.md`, `CONTRIBUTING.md`, `Instinct/README.md`,
`Radeon/README.md`, `Ryzen/README.md`, and each product line's
`_template/{README.md,scripts/README.md,configs/README.md,docker/README.md,results/README.md}`.

**Interfaces:** Root navigation links to product lines and their local templates.
Contribution instructions copy the matching product-line template into a recipe
path. No root-level `templates/` or `common/` directories remain.

- [x] Create English navigation, empty recipe indexes, and contribution instructions.
- [x] Create a deployment template in each product line covering environment, deployment, tuning, validation, results, and troubleshooting.
- [x] Check required files, relative Markdown links, template copy layout, and `git diff --check`.
- [x] Review the complete documentation diff and preserve the existing tracked files.
- [ ] Commit, push the initialization to the repository, and verify the remote tree.

This change needs document and copy-layout checks, not application unit tests.
