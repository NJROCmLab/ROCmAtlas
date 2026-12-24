# Contributing to ROCmAtlas

Use English for deployment documents, comments and navigation.

## Keep the layout small

Use `<product-line>/<hardware>/<model>/`, where the product line is `Instinct`,
`Radeon` or `Ryzen`. Reuse the existing hardware directory name exactly
(for example, `Instinct/MI308X/` or `Radeon/R9600D/`). Use lowercase,
hyphen-separated model/method names.
A hardware directory can contain any number of model directories. For another
MI308X model, add `Instinct/MI308X/<model>/` alongside `glm-5.2/`; for another
method of an existing model, add files inside that model's directory.

For each method, keep `<method>.md` and `<method>-results.csv` together in the
model directory. Put environment requirements, version pins, commands,
configuration explanations, validation scope and troubleshooting in the `.md`.
Keep model directories focused on deployment guides and result CSVs. Put
hardware troubleshooting material in a separate hardware-level directory.
Use a hardware-level index, as in `Instinct/MI308X/README.md` or
`Radeon/R9600D/README.md`. Do not add model-level README files or placeholder
README files in empty directories.

Keep raw logs, intermediate experiments, temporary outputs, source snapshots,
model weights and container archives outside Git. Document an external artifact
location and checksum where the user needs one.

## Start from the local template

Run from the repository root, replacing the placeholders:

```bash
product_line='Instinct'
model_dir="$product_line/<hardware>/<model>"
method='<method>'
mkdir -p "$model_dir"
cp -n "$product_line/_template.md" "$model_dir/$method.md"
```

Use [Instinct/_template.md](Instinct/_template.md),
[Radeon/_template.md](Radeon/_template.md), or
[Ryzen/_template.md](Ryzen/_template.md). Choose a new method filename, fill in
its guide and add the result CSV alongside it.

## Write for the person deploying the model

Use the published image for each method. Keep guides focused on the published
model, environment, image, launch, API usage, test settings, performance
results and practical troubleshooting. Link the exact model and precision on
ModelScope when available. Exclude unpublished candidates and explanations of
why other methods were not selected; keep their evidence separately. Describe
the selected engine directly without unrelated comparisons to other engines. Omit image
lineage, source CSV hashes, original-machine paths, archive inventories and
repository-maintenance notes.
Keep internal provenance outside the deployment guide. Include runtime paths
only where the deployment commands need them.

Identify hardware by model only in public guides, examples and results.
Omit hostnames, internal node labels, private IP addresses, local usernames,
serial numbers and machine-specific paths. Use variables for local settings.

## Document the image pull

Publish a ready-to-run Docker Hub image containing the runtime dependencies,
required fixes and fixed defaults for the documented deployment. Readers must
be able to pull and run that image without building an image or installing
runtime packages or source patches. Document host prerequisites, model weights,
datasets, mounts and user-specific configuration separately where needed.

Use an available Docker Hub image as the deployment entry point. Include its
full `docker.io/<namespace>/<repository>:<tag>` reference. Keep the pull block
to one line: `docker pull <image-reference>`, with the literal image address
and no variable setup or inspection commands. Use the same image reference
in `docker run`; define runtime variables in the launch section if needed. Record the
registry manifest digest separately from the Docker image ID. Check that paths,
entrypoints and arguments match that image. Describe the runtime contents and
test environment. A retag or rebuild with matching runtime contents can use the
same recipe and environment description; a different image ID alone is not a
change in the runtime. Record actual dependency, source or configuration
differences when present. Use an image only after its Docker Hub reference is
available and verified.

## Show the service command

Keep stable runtime environment settings in the image when appropriate, while
showing the complete server command and key arguments in the guide. Keep model
paths, allocated device selection and other host-specific settings configurable.
Match the image entrypoint and avoid duplicating it when passing arguments. For
small image configuration changes, retain the existing tag when appropriate;
record the updated manifest digest and image ID, verify the published image, and
preserve the distinction between historical measurements and new validation.

## Record reproducible conditions

- Exact hardware, device count, memory and topology where relevant.
- OS/kernel, ROCm/driver, framework and dependency versions or source commits.
- Image identity, model revision, weight format, compute and cache precision.
- Complete preparation, launch, readiness, functional-check and benchmark commands.
- Measurement dates, inputs/outputs, concurrency, request count, warmup,
  sampling, metric definitions and units.
- Validation outcome, known limitations and source references.

Include a `Test setting` / `Value` table in each deployment guide, based on the
published results. Use workload-specific settings, including video resolution,
frames, frame rate and denoising steps where applicable. Mark unrecorded values
as such and do not infer missing measurements.

Keep result CSVs focused on performance metrics and the test settings needed to
interpret them. Omit task IDs, hashes, image IDs, source paths and repeated
platform/model labels. Put necessary runtime/version details and shared
settings in the guide; retain internal provenance separately.
Retain a readable configuration label only where it distinguishes result groups
measured under different conditions.

Compare matched workloads and identify distinct configurations in the CSV.
Record measurement dates and the environment for each result group. Keep
missing metrics blank and describe the measured test coverage accurately.
Keep credentials and private access details out of committed files.

## Name deployment methods

In the hardware `Models` table, name each deployment method with the inference
engine, precision and parallelism, in that order. Add the speculative-decoding
method and draft count only when enabled. For mixed precision or multiple GPU
layouts, specify the actual weight formats and supported layouts.

Use the title `<Model> — <Engine> on <Hardware>` in each deployment guide and
add a `Configuration` subtitle with precision, parallelism and, when enabled,
speculative decoding. Use the settings of the deployment command for the name;
keep benchmark configuration differences explicit in the results section.

## Update navigation

Stage each guide with its matching results CSV, then run the following commands
from the repository root.

```bash
python3 .github/scripts/update_readmes.py
python3 .github/scripts/update_readmes.py --check
```

Review and stage the generated README changes. The script maintains the root
hardware table and deployment updates, the Instinct, Radeon and Ryzen model
lists, and the method tables for each hardware directory. It derives new rows
from guide titles and matches existing descriptions by guide path. Review
generated labels, add any device details and refine result descriptions in
the hardware table. Keep the model link first, followed by the guide and CSV.
For new entries, check the date in Deployment updates. The default uses the
guide's addition date in Git or the current date for an uncommitted guide.

Keep translated quick starts such as `Readme_CN.md` and troubleshooting prose
under manual control. Link them from the appropriate hardware page. Pull
requests check the generated indexes. On pushes to main the README indexes
workflow commits changed indexes only. A missing guide or CSV fails the check.
