# Contributing to ROCmAtlas

Use English for deployment documents, comments and navigation.

## Keep the layout small

Use `<product-line>/<hardware>/<model>/`, where the product line is `Instinct`,
`Radeon` or `Ryzen`. Use lowercase, hyphen-separated hardware/model/method names.
A hardware directory can contain any number of model directories. For another
MI308X model, add `Instinct/mi308x/<model>/` alongside `glm-5.2/`; for another
method of an existing model, add files inside that model's directory.

For each method, keep `<method>.md` and `<method>-results.csv` together in the
model directory. Put environment requirements, version pins, commands,
configuration explanations, validation scope and troubleshooting in the `.md`.
Create a directory only when required scripts or configuration files justify it.
Do not add navigation-only README files at hardware/model levels or placeholder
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

## Document the image pull

Use an available Docker Hub image as the deployment entry point. Include its
full `docker.io/<namespace>/<repository>:<tag>` reference, an explicit
`docker pull` command and the same image variable in `docker run`. Record the
registry manifest digest separately from the Docker image ID. Check that paths,
entrypoints and arguments match that image. Identify any benchmark results
measured on a different image. If a Docker Hub image is unavailable, state that
publication is pending instead of inventing an address.

## Record reproducible conditions

- Exact hardware, device count, memory and topology where relevant.
- OS/kernel, ROCm/driver, framework and dependency versions or source commits.
- Image identity, model revision, weight format, compute and cache precision.
- Complete preparation, launch, readiness, functional-check and benchmark commands.
- Measurement dates, inputs/outputs, concurrency, request count/rate, warmup,
  sampling, seed, metric definitions and units.
- Validation outcome, known limitations and source references.

Compare matched workloads and identify distinct configurations in the CSV.
Historical results and current-host reproductions must remain distinct. Missing
metrics stay blank; partial or older tests must not be labeled final acceptance
for a different deployment. Keep credentials and private access details out of
committed files.

## Update navigation

Link the guide and CSV directly from the product-line README. Add a concise
entry to the root README's [Deployment updates](README.md#deployment-updates)
with the addition date, platform and method link, newest first. Keep benchmark
dates and detailed results in the method document and CSV.
