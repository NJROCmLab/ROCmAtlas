# DeepSeek-V4.1-Flash-1017 — Native ATOM on MI308X

**Configuration:** FP4/FP8 weights · BF16 KV · TP4 / 2 × TP4 · DSpark23 / DSpark2

## Model and image

- Model: [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- Image: `rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209`
- Context: 1,048,576 tokens including output

```bash
docker pull rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209
```

## Test settings

| Item | Setting |
| --- | --- |
| Measurement date | 2026-12-11 |
| Dataset | PG19, English-to-Chinese translation |
| Benchmark | `vllm bench serve`, OpenAI chat API |
| Input / output | 1,000, 8,000, 32,000, 128,000 / 1,024 tokens; 1,048,305 / 256 tokens |
| Concurrency | 1, 4, 8, 16, 32; 1M input: 1, 4, 8 |
| Requests | 64 per point; 1M input: 8 per point |
| Sampling | Temperature 0.7, top-p 1, `ignore_eos=true` |
| Prefix cache | Disabled |

[Complete benchmark results](native-atom-results.csv) include request counts, output and total throughput, request rate, mean, P50 and P99 TTFT, TPOT, ITL and end-to-end latency.

## Part 1: 4-GPU short requests

**Configuration:** FP4/FP8 weights · BF16 KV · TP4 · DSpark23 · short requests

### Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × MI308X |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Image | `rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209` |
| Precision | FP4 expert / FP8 weights, BF16 KV cache, FP8 index cache; BF16 `wo_b` |
| Context | 1,048,576 tokens |
| Serving | TP4, DSpark23, max sequences 32, memory utilization 0.95 |


### Start the service

Set `model_dir` to the checkpoint directory and `result_dir` to a writable
directory. Set the CPU sets to match the NUMA topology of the assigned GPUs.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
result_dir=/path/to/results
image=rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209
cpu_a='0-95,192-287'
mkdir -p "$result_dir/logs" "$result_dir/traces-a"

# Engine: /opt/venv/bin/python3 -u -m atom.entrypoints.openai_server
docker run -d --name dsv41-short \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt label=disable --cpuset-cpus "$cpu_a" \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:524288 --ulimit stack=67108864:67108864 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" -v "$result_dir/traces-a:/traces" \
  --mount type=volume,src=dsv41-short-aiter,dst=/root/.aiter/aiter-jit,volume-nocopy \
  "$image" short server \
  --model /models/DeepSeek-V4.1-Flash-1017 --served-model-name DeepSeek-V4.1-Flash-1017 \
  --host 0.0.0.0 --server-port 18000 --port 18131 \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --kv-cache-dtype bf16 --index-cache-dtype fp8 --max-model-len 1048576 \
  --max-num-batched-tokens 12288 --max-num-seqs 32 --gpu-memory-utilization 0.95 \
  --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,12,16,24,32]' \
  --torch-profiler-dir /traces --method dspark --num-speculative-tokens 23 \
  --disable-uvicorn-access-log --timeout-keep-alive 120 --no-enable_prefix_caching
```

Check readiness and send a request:

```bash
curl --fail http://127.0.0.1:18000/health
curl --fail http://127.0.0.1:18000/v1/models
curl --fail http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25?"}],"temperature":0,"max_tokens":128}'
```


### Performance results

| Input / output tokens | Concurrency | Successful / requests | Output throughput (tok/s) | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 / 1,024 | 1 | 64 / 64 | 140.23 | 238.93 | 6.90 | 7,300.59 |
| 1,000 / 1,024 | 4 | 64 / 64 | 307.04 | 304.63 | 12.58 | 13,170.81 |
| 1,000 / 1,024 | 8 | 64 / 64 | 445.20 | 532.93 | 16.90 | 17,822.48 |
| 1,000 / 1,024 | 16 | 64 / 64 | 599.77 | 894.66 | 24.63 | 26,087.60 |
| 1,000 / 1,024 | 32 | 64 / 64 | 793.90 | 1,325.46 | 36.77 | 38,941.70 |
| 8,000 / 1,024 | 1 | 64 / 64 | 127.79 | 812.81 | 7.04 | 8,011.32 |
| 8,000 / 1,024 | 4 | 64 / 64 | 258.33 | 973.55 | 14.35 | 15,655.08 |
| 8,000 / 1,024 | 8 | 64 / 64 | 332.55 | 1,314.17 | 22.40 | 24,229.66 |
| 8,000 / 1,024 | 16 | 64 / 64 | 422.19 | 2,546.50 | 34.30 | 37,632.31 |
| 8,000 / 1,024 | 32 | 64 / 64 | 517.61 | 6,818.64 | 53.26 | 61,306.64 |
| 32,000 / 1,024 | 1 | 64 / 64 | 93.20 | 3,044.70 | 7.76 | 10,985.20 |
| 32,000 / 1,024 | 4 | 64 / 64 | 163.44 | 3,226.21 | 21.19 | 24,901.96 |
| 32,000 / 1,024 | 8 | 64 / 64 | 200.82 | 4,444.85 | 35.10 | 40,348.38 |
| 32,000 / 1,024 | 16 | 64 / 64 | 233.00 | 8,808.50 | 59.22 | 69,388.86 |
| 32,000 / 1,024 | 32 | 64 / 64 | 256.82 | 25,200.59 | 98.05 | 125,510.74 |
| 128,000 / 1,024 | 1 | 64 / 64 | 51.87 | 11,763.01 | 7.80 | 19,740.14 |
| 128,000 / 1,024 | 4 | 64 / 64 | 69.65 | 13,198.00 | 44.48 | 58,698.59 |
| 128,000 / 1,024 | 8 | 64 / 64 | 75.57 | 18,257.52 | 87.71 | 107,985.39 |
| 128,000 / 1,024 | 16 | 64 / 64 | 79.92 | 36,234.56 | 164.01 | 204,016.02 |
| 128,000 / 1,024 | 32 | 64 / 64 | 83.03 | 103,480.75 | 282.49 | 392,470.54 |
| 1,048,305 / 256 | 1 | 8 / 8 | 1.87 | 135,141.23 | 8.18 | 137,225.91 |
| 1,048,305 / 256 | 4 | 8 / 8 | 1.93 | 278,969.30 | 984.54 | 530,027.71 |
| 1,048,305 / 256 | 8 | 8 / 8 | 1.94 | 701,766.91 | 1,375.20 | 1,052,443.33 |

## Part 2: 4-GPU long requests

**Configuration:** FP4/FP8 weights · BF16 KV · TP4 · DSpark2 · long requests

### Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × MI308X |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Image | `rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209` |
| Precision | FP4 expert / FP8 weights, BF16 KV cache, FP8 index cache; FP8 FNUZ `wo_b` |
| Context | 1,048,576 tokens |
| Serving | TP4, DSpark2, max sequences 32, gateway concurrency 64 |


### Start the service

Set `model_dir` to the checkpoint directory and `result_dir` to a writable
directory. Set the CPU sets to match the NUMA topology of the assigned GPUs.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
result_dir=/path/to/results
image=rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209
cpu_a='0-95,192-287'
mkdir -p "$result_dir/logs" "$result_dir/traces-a"

# Engine: /opt/venv/bin/python3 -u -m atom.entrypoints.openai_server
docker run -d --name dsv41-long4-a \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt label=disable --cpuset-cpus "$cpu_a" \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:524288 --ulimit stack=67108864:67108864 \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3 -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" -v "$result_dir/traces-a:/traces" \
  --mount type=volume,src=dsv41-long4-a-aiter,dst=/root/.aiter/aiter-jit,volume-nocopy \
  "$image" long server \
  --model /models/DeepSeek-V4.1-Flash-1017 --served-model-name DeepSeek-V4.1-Flash-1017 \
  --host 0.0.0.0 --server-port 18130 --port 18131 \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --kv-cache-dtype bf16 --index-cache-dtype fp8 --max-model-len 1048576 \
  --max-num-batched-tokens 12288 --max-num-seqs 32 --gpu-memory-utilization 0.97 \
  --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,12,16,24,30,32]' \
  --torch-profiler-dir /traces --method dspark --num-speculative-tokens 2 \
  --prefill-admit-policy interval \
  --disable-uvicorn-access-log --timeout-keep-alive 120 --no-enable_prefix_caching

docker run -d --name dsv41-long4-gateway --network host --ipc host \
  --ulimit nofile=65536:524288 --security-opt label=disable \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" -v "$result_dir:/data/results" \
  --entrypoint /usr/local/bin/atomesh "$image" launch \
  --host 0.0.0.0 --port 18000 --model-path /models/DeepSeek-V4.1-Flash-1017 \
  --worker-urls http://127.0.0.1:18130 --policy dp_sticky \
  --balance-abs-threshold 0 --balance-rel-threshold 1.0 --disable-circuit-breaker \
  --queue-size 10000 --queue-timeout-secs 14400 --request-timeout-secs 14400 \
  --log-dir /data/results/logs --log-level info --prometheus-port 29090 \
  --max-concurrent-requests 64
```

Check readiness and send a request:

```bash
curl --fail http://127.0.0.1:18000/health
curl --fail http://127.0.0.1:18000/v1/models
curl --fail http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25?"}],"temperature":0,"max_tokens":128}'
```


### Performance results

| Input / output tokens | Concurrency | Successful / requests | Output throughput (tok/s) | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 / 1,024 | 1 | 64 / 64 | 131.76 | 232.07 | 7.37 | 7,770.16 |
| 1,000 / 1,024 | 4 | 64 / 64 | 341.81 | 319.26 | 11.31 | 11,889.15 |
| 1,000 / 1,024 | 8 | 64 / 64 | 483.48 | 796.35 | 15.61 | 16,765.54 |
| 1,000 / 1,024 | 16 | 64 / 64 | 707.10 | 612.74 | 21.41 | 22,511.66 |
| 1,000 / 1,024 | 32 | 64 / 64 | 976.93 | 1,287.50 | 30.24 | 32,225.06 |
| 8,000 / 1,024 | 1 | 64 / 64 | 122.16 | 824.07 | 7.39 | 8,380.57 |
| 8,000 / 1,024 | 4 | 64 / 64 | 292.67 | 966.48 | 12.64 | 13,894.79 |
| 8,000 / 1,024 | 8 | 64 / 64 | 400.15 | 1,326.23 | 18.53 | 20,285.44 |
| 8,000 / 1,024 | 16 | 64 / 64 | 534.42 | 2,232.10 | 27.30 | 30,156.57 |
| 8,000 / 1,024 | 32 | 64 / 64 | 678.89 | 5,723.95 | 40.61 | 47,267.79 |
| 32,000 / 1,024 | 1 | 64 / 64 | 102.56 | 2,353.55 | 7.46 | 9,982.24 |
| 32,000 / 1,024 | 4 | 64 / 64 | 204.96 | 2,566.74 | 16.95 | 19,910.23 |
| 32,000 / 1,024 | 8 | 64 / 64 | 250.84 | 3,452.94 | 28.38 | 32,485.10 |
| 32,000 / 1,024 | 16 | 64 / 64 | 299.35 | 7,102.43 | 46.08 | 54,244.20 |
| 32,000 / 1,024 | 32 | 64 / 64 | 337.95 | 19,727.33 | 74.45 | 95,893.20 |
| 128,000 / 1,024 | 1 | 64 / 64 | 61.69 | 8,906.46 | 7.52 | 16,597.10 |
| 128,000 / 1,024 | 4 | 64 / 64 | 89.82 | 10,032.11 | 34.67 | 45,501.56 |
| 128,000 / 1,024 | 8 | 64 / 64 | 97.72 | 14,199.15 | 67.89 | 83,651.17 |
| 128,000 / 1,024 | 16 | 64 / 64 | 104.32 | 28,449.82 | 125.18 | 156,505.24 |
| 128,000 / 1,024 | 32 | 64 / 64 | 108.80 | 80,336.19 | 214.67 | 299,946.47 |
| 1,048,305 / 256 | 1 | 8 / 8 | 3.01 | 83,069.41 | 7.81 | 85,061.81 |
| 1,048,305 / 256 | 4 | 8 / 8 | 3.18 | 188,905.43 | 523.66 | 322,438.96 |
| 1,048,305 / 256 | 8 | 8 / 8 | 3.19 | 427,085.62 | 841.94 | 641,781.25 |

## Part 3: 8-GPU long requests

**Configuration:** FP4/FP8 weights · BF16 KV · 2 × TP4 · DSpark2 · long requests

### Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 8 × MI308X, two independent TP4 workers |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Image | `rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209` |
| Precision | FP4 expert / FP8 weights, BF16 KV cache, FP8 index cache; FP8 FNUZ `wo_b` |
| Context | 1,048,576 tokens |
| Serving | 2 × TP4, DSpark2, max sequences 32 per worker, gateway concurrency 64 |


### Start the service

Set `model_dir` to the checkpoint directory and `result_dir` to a writable
directory. Set the CPU sets to match the NUMA topology of the assigned GPUs.

```bash
model_dir=/path/to/DeepSeek-V4.1-Flash-1017
result_dir=/path/to/results
image=rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209
cpu_a='0-95,192-287'
cpu_b='96-191,288-383'
mkdir -p "$result_dir/logs" "$result_dir/traces-a" "$result_dir/traces-b"

# Engine: /opt/venv/bin/python3 -u -m atom.entrypoints.openai_server
docker run -d --name dsv41-long8-a \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt label=disable --cpuset-cpus "$cpu_a" \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:524288 --ulimit stack=67108864:67108864 \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3 -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" -v "$result_dir/traces-a:/traces" \
  --mount type=volume,src=dsv41-long8-a-aiter,dst=/root/.aiter/aiter-jit,volume-nocopy \
  "$image" long server \
  --model /models/DeepSeek-V4.1-Flash-1017 --served-model-name DeepSeek-V4.1-Flash-1017 \
  --host 0.0.0.0 --server-port 18130 --port 18131 \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --kv-cache-dtype bf16 --index-cache-dtype fp8 --max-model-len 1048576 \
  --max-num-batched-tokens 12288 --max-num-seqs 32 --gpu-memory-utilization 0.97 \
  --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,12,16,24,30,32]' \
  --torch-profiler-dir /traces --method dspark --num-speculative-tokens 2 \
  --prefill-admit-policy interval \
  --disable-uvicorn-access-log --timeout-keep-alive 120 --no-enable_prefix_caching

docker run -d --name dsv41-long8-b \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt label=disable --cpuset-cpus "$cpu_b" \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:524288 --ulimit stack=67108864:67108864 \
  -e ROCR_VISIBLE_DEVICES=4,5,6,7 -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" -v "$result_dir/traces-b:/traces" \
  --mount type=volume,src=dsv41-long8-b-aiter,dst=/root/.aiter/aiter-jit,volume-nocopy \
  "$image" long server \
  --model /models/DeepSeek-V4.1-Flash-1017 --served-model-name DeepSeek-V4.1-Flash-1017 \
  --host 0.0.0.0 --server-port 18132 --port 18133 \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --kv-cache-dtype bf16 --index-cache-dtype fp8 --max-model-len 1048576 \
  --max-num-batched-tokens 12288 --max-num-seqs 32 --gpu-memory-utilization 0.97 \
  --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,12,16,24,30,32]' \
  --torch-profiler-dir /traces --method dspark --num-speculative-tokens 2 \
  --prefill-admit-policy interval \
  --disable-uvicorn-access-log --timeout-keep-alive 120 --no-enable_prefix_caching

docker run -d --name dsv41-long8-gateway --network host --ipc host \
  --ulimit nofile=65536:524288 --security-opt label=disable \
  -v "$model_dir:/models/DeepSeek-V4.1-Flash-1017:ro" -v "$result_dir:/data/results" \
  --entrypoint /usr/local/bin/atomesh "$image" launch \
  --host 0.0.0.0 --port 18000 --model-path /models/DeepSeek-V4.1-Flash-1017 \
  --worker-urls http://127.0.0.1:18130 http://127.0.0.1:18132 --policy dp_sticky \
  --balance-abs-threshold 0 --balance-rel-threshold 1.0 --disable-circuit-breaker \
  --queue-size 10000 --queue-timeout-secs 14400 --request-timeout-secs 14400 \
  --log-dir /data/results/logs --log-level info --prometheus-port 29090 \
  --max-concurrent-requests 64
```

Check readiness and send a request:

```bash
curl --fail http://127.0.0.1:18000/health
curl --fail http://127.0.0.1:18000/v1/models
curl --fail http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25?"}],"temperature":0,"max_tokens":128}'
```


### Performance results

| Input / output tokens | Concurrency | Successful / requests | Output throughput (tok/s) | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 / 1,024 | 1 | 64 / 64 | 130.31 | 232.46 | 7.45 | 7,856.47 |
| 1,000 / 1,024 | 4 | 64 / 64 | 439.88 | 249.46 | 8.74 | 9,188.54 |
| 1,000 / 1,024 | 8 | 64 / 64 | 672.33 | 312.71 | 11.38 | 11,952.96 |
| 1,000 / 1,024 | 16 | 64 / 64 | 958.10 | 474.08 | 15.53 | 16,356.88 |
| 1,000 / 1,024 | 32 | 64 / 64 | 1,395.77 | 1,164.73 | 20.71 | 22,349.90 |
| 8,000 / 1,024 | 1 | 64 / 64 | 122.23 | 823.05 | 7.38 | 8,375.45 |
| 8,000 / 1,024 | 4 | 64 / 64 | 395.28 | 883.24 | 9.20 | 10,295.70 |
| 8,000 / 1,024 | 8 | 64 / 64 | 581.65 | 1,069.32 | 12.52 | 13,882.32 |
| 8,000 / 1,024 | 16 | 64 / 64 | 795.18 | 1,534.35 | 18.21 | 20,164.89 |
| 8,000 / 1,024 | 32 | 64 / 64 | 1,071.50 | 3,344.27 | 25.69 | 29,620.57 |
| 32,000 / 1,024 | 1 | 64 / 64 | 102.70 | 2,349.01 | 7.45 | 9,969.29 |
| 32,000 / 1,024 | 4 | 64 / 64 | 305.45 | 2,522.80 | 10.54 | 13,308.67 |
| 32,000 / 1,024 | 8 | 64 / 64 | 407.56 | 2,950.82 | 16.58 | 19,908.60 |
| 32,000 / 1,024 | 16 | 64 / 64 | 500.31 | 4,672.30 | 27.01 | 32,304.84 |
| 32,000 / 1,024 | 32 | 64 / 64 | 599.58 | 11,134.68 | 41.61 | 53,704.95 |
| 128,000 / 1,024 | 1 | 64 / 64 | 61.73 | 8,902.96 | 7.51 | 16,587.21 |
| 128,000 / 1,024 | 4 | 64 / 64 | 154.94 | 11,182.29 | 14.72 | 26,236.98 |
| 128,000 / 1,024 | 8 | 64 / 64 | 179.11 | 11,927.14 | 32.85 | 45,529.19 |
| 128,000 / 1,024 | 16 | 64 / 64 | 194.79 | 20,059.56 | 62.09 | 83,577.35 |
| 128,000 / 1,024 | 32 | 64 / 64 | 208.48 | 45,303.55 | 108.52 | 156,318.25 |
| 1,048,305 / 256 | 1 | 8 / 8 | 3.01 | 83,033.46 | 8.27 | 85,141.50 |
| 1,048,305 / 256 | 4 | 8 / 8 | 6.20 | 160,408.02 | 12.79 | 163,668.87 |
| 1,048,305 / 256 | 8 | 8 / 8 | 6.33 | 258,248.30 | 252.59 | 322,657.54 |

[Back to MI308X](../README.md)
