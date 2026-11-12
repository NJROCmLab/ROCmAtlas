#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE="${BASE_IMAGE:-glm53-runtime-base:20260909-validated}"
GLM52_IMAGE="${GLM52_IMAGE:-glm52-atom:mi308x-patched-20260828}"
IMAGE="${IMAGE:-glm5-atom-unified:20260909}"
ATOM_COMMIT="${ATOM_COMMIT:-a2c368c587a94dd093c5260e6cda44d3761c292f}"

docker image inspect "${BASE_IMAGE}" >/dev/null
docker image inspect "${GLM52_IMAGE}" >/dev/null
test -s "${SCRIPT_DIR}/atom-source.tar.gz"
echo 'dba8f8c04043db4508da2ba8f032a675b959a3ef4cf1d8071493a2eb9be3be4e  atom-glm53-mm-mtp.tar.gz' \
  | (cd "${SCRIPT_DIR}" && sha256sum --check)

docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --build-arg "GLM52_IMAGE=${GLM52_IMAGE}" \
  --build-arg "ATOM_COMMIT=${ATOM_COMMIT}" \
  --tag "${IMAGE}" \
  "${SCRIPT_DIR}"

docker image inspect "${IMAGE}" --format \
  'built={{.Id}} size={{.Size}} revision={{index .Config.Labels "org.opencontainers.image.revision"}} models={{index .Config.Labels "ai.atom.models"}}'
