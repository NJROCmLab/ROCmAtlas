#!/usr/bin/env bash
set -euo pipefail

readonly RESULT_ROOT="/data/results"
readonly BENCHMARK_SCRIPT="/data/models/run_benchmarks_glm5.sh"

if [[ ! -x "$BENCHMARK_SCRIPT" ]]; then
  echo "Benchmark script is missing or not executable: $BENCHMARK_SCRIPT" >&2
  exit 1
fi

if [[ ! -d "$RESULT_ROOT" || ! -w "$RESULT_ROOT" ]]; then
  echo "Result directory is missing or not writable: $RESULT_ROOT" >&2
  exit 1
fi

cd "$RESULT_ROOT"
exec "$BENCHMARK_SCRIPT"
