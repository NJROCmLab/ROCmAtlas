# DeepSeek-V4.1-Flash-1017 — Native ATOM on MI308X

**Configuration:** FP4/FP8 weights · BF16 KV · 2 × TP4 · DSpark2 · long requests

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 8 × MI308X, two independent TP4 workers |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Image | `rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209` |
| Precision | FP4 expert / FP8 weights, BF16 KV cache, FP8 index cache; FP8 FNUZ `wo_b` |
| Context | 1,048,576 tokens |
| Serving | 2 × TP4, DSpark2, max sequences 32 per worker, gateway concurrency 64 |

## Pull the deployment image

```bash
docker pull rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209
```

## Start the service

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

## Test settings and results

| Item | Setting |
| --- | --- |
| Dataset | PG19, English-to-Chinese translation |
| Benchmark | vLLM serving benchmark, OpenAI chat API |
| Sampling | Temperature 0.7, top-p 1, `ignore_eos=true`; prefix cache disabled |
| Scenarios | 131,072 / 1,024 and 511,018–511,021 / 64,000 input / output tokens; 1,048,576-token context boundary |

| Input / output | Concurrency | Requests | Output throughput |
| --- | ---: | ---: | ---: |
| 511,018–511,021 / 64,000 | 60 | 300 per round | 1,809.46–1,820.84 tok/s across three rounds |

[Complete measured metrics](native-atom-long8-results.csv) include TTFT, TPOT, ITL, end-to-end latency, and output throughput where recorded. The repeated-character fraction uses repeated exact 64-character spans.

[Back to MI308X](../README.md)
