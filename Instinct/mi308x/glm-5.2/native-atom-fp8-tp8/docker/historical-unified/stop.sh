#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  glm52) container_name="glm52-atom-unified" ;;
  glm53) container_name="glm53-flash-atom-unified" ;;
  *) echo "Usage: $0 {glm52|glm53}" >&2; exit 2 ;;
esac

docker rm -f "${container_name}"
