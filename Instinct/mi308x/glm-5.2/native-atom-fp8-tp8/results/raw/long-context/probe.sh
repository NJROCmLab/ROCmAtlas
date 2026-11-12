#!/usr/bin/env bash
# 探 GLM-5.2 (deploy_glm52.sh, gmu=0.83, pool_blocks=44631 → 714,096 tok) 的上下文上限
set -uo pipefail
CTR=atom_glm52
MODEL=/data/models/GLM-5.2-FP8

probe() {
  local ISL="$1" OSL="$2" TAG="$3"
  echo "########## $TAG : ISL=$ISL OSL=$OSL ##########"
  docker exec "$CTR" bash -lc "cd /app/ATOM && timeout 600 python -m atom.benchmarks.benchmark_serving \
    --backend vllm --model GLM-5.2-FP8 --tokenizer $MODEL --base-url http://127.0.0.1:8000 \
    --dataset-name random --random-input-len $ISL --random-output-len $OSL \
    --random-range-ratio 1.0 --num-prompts 1 --max-concurrency 1 \
    --request-rate inf --ignore-eos --percentile-metrics ttft,tpot,itl,e2el" 2>&1 \
    | grep -vE '^\s*[0-9]+%\|' \
    | grep -E 'Successful|duration|Total input|Total generated|Output token throughput|Mean TTFT|Mean E2EL|Validation error|error|Error|Warning|warning'
  echo
}

probe 1048575 1  "A_总长正好1M"
probe 524288  8  "B_对照512K"
