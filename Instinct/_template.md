# <Model> — <Method> on <Hardware>

Copy this file to `Instinct/<hardware>/<model>/<method>.md` and replace all
placeholders. Keep the result CSV beside it as `<method>-results.csv`.

## Status

- Last validated: YYYY-MM-DD, or Not verified.
- Validation: Draft / Historical / Reproduced on the recorded host.
- Workload and supported conditions: fill in.

## Environment

| Component | Exact configuration |
| --- | --- |
| Hardware / device count / memory | Fill in |
| OS / kernel / GPU driver / ROCm | Fill in |
| Framework / version / source revision | Fill in |
| Container image / immutable identity | Fill in |
| Model / revision / weight format | Fill in |
| Weight / compute / cache precision | Fill in |
| Parallelism / memory / scheduling | Fill in |

## Pull the image

Use the published Docker Hub reference for this method. Replace the placeholders:

```bash
export DEPLOY_IMAGE='docker.io/<namespace>/<repository>:<tag>'
docker pull "$DEPLOY_IMAGE"
docker image inspect "$DEPLOY_IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
```

Record the manifest digest and image ID separately. Use `"$DEPLOY_IMAGE"` in the
launch command, with the runtime paths and entrypoint belonging to that image.

## Deployment

Document model/image prerequisites, preparation and complete launch commands.
State the working directory, environment variables, required mounts and ports.
Explain readiness checks, a minimal functional request, and shutdown commands.

## Results

Keep the CSV focused on performance and test configuration. Document necessary
version/source details and shared settings in this guide; omit operational
identifiers, hashes and paths from the CSV.

Link `<method>-results.csv`. Record measurement dates, input/output lengths or
shapes, concurrency, request count/rate, warmup, sampling, seed and metric units.
Keep distinct configurations identifiable in the CSV. Explain which results
validate the documented deployment and which have narrower or historical scope.
Do not label incomplete tests as full acceptance or infer a speedup from
unmatched workloads.

## Limitations and troubleshooting

Record observed issues, unsupported conditions, unverified assumptions and fixes
needed to use this deployment. Include source references or artifact locations
where useful. Historical evidence is not a new measurement on the current host.

Create extra directories only for supporting scripts or configuration files
that the deployment actually requires. Keep raw logs, temporary outputs and
optimization history outside the repository.
