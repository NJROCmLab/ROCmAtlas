#!/bin/bash

# 配置路径和参数
MODEL_PATH="glm-5.2-fp8"
TOKENIZER_PATH="/data/models/GLM-5.2-FP8"
DATASET_PATH="/data/models/ShareGPT_V3_unfiltered_cleaned_split.json"
HOST="0.0.0.0"
PORT="8000"

# 输入长度列表
INPUT_LENS=(1000 3000 8000 12000 16000 32000 64000 128000)
# 输出长度列表
OUTPUT_LENS=(1024)
# 并发数列表
CONCURRENCY_LIST=(1 8 16 32 64 128 256)

# 输出结果目录
RESULT_DIR="./bench_results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULT_DIR"

echo "Starting benchmark suite..."
echo "Results will be saved to: $RESULT_DIR"
echo

# 循环测试每种组合
for concurrency in "${CONCURRENCY_LIST[@]}"; do
  for input_len in "${INPUT_LENS[@]}"; do
    for output_len in "${OUTPUT_LENS[@]}"; do
      NUM_PROMPT=$((concurrency * 10))
      if [ "$NUM_PROMPT" -gt 256 ]; then
        NUM_PROMPT=256
      fi
      WARMUP_REQUESTS=$((concurrency * 5))
      if [ "$WARMUP_REQUESTS" -gt 64 ]; then
        WARMUP_REQUESTS=64
      fi
      echo "Running: input=${input_len}, output=${output_len}, concurrency=${concurrency}"
      OUTPUT_FILE="${RESULT_DIR}/input${input_len}_output${output_len}_conc${concurrency}.log"
#      python3 -m sglang.bench_serving \
#        --model "$MODEL_PATH" \
#        --tokenizer "$TOKENIZER_PATH" \
#        --dataset-name random \
#        --dataset-path "$DATASET_PATH" \
#        --random-input-len "$input_len" \
#        --random-output-len "$output_len" \
#        --num-prompt "$NUM_PROMPT" \
#        --max-concurrency "$concurrency" \
#        --warmup-requests "$WARMUP_REQUESTS" \
#        --host "$HOST" \
#        --port "$PORT" \
      vllm bench serve \
  	--backend vllm \
  	--host "$HOST" \
  	--port "$PORT" \
  	--endpoint /v1/completions \
  	--dataset-name random \
  	--model "$MODEL_PATH" \
  	--tokenizer "$TOKENIZER_PATH" \
  	--seed 12345 \
  	--random-input-len "$input_len" \
  	--random-output-len "$output_len" \
  	--num-prompts "$NUM_PROMPT" \
  	--max-concurrency "$concurrency" \
  	--request-rate 8 \
  	--metric-percentiles 95,99 \
  	--trust-remote-code \
  	--tokenizer-mode auto \
        | tee "$OUTPUT_FILE"

      echo "Completed: input=${input_len},output=${output_len}, concurrency=${concurrency} → saved to $OUTPUT_FILE"
      echo "----------------------------------------"
    done
  done
done

echo
echo "All benchmarks completed! Results in: $RESULT_DIR"

