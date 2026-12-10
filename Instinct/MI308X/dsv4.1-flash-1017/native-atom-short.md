# DeepSeek-V4.1-Flash-1017 — Native ATOM on MI308X

**Configuration:** FP4/FP8 weights · BF16 KV · TP4 · DSpark23 · short requests

## Environment and configuration

| Item | Configuration |
| --- | --- |
| Hardware | 4 × MI308X |
| Model | [DeepSeek-V4.1-Flash-1017](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Image | `rocmatlas/rocm_atom:gfx942-atom-dsv41-1017-20261209` |
| Precision | FP4 expert / FP8 weights, BF16 KV cache, FP8 index cache; BF16 `wo_b` |
| Context | 1,048,576 tokens |
| Serving | TP4, DSpark23, max sequences 32, memory utilization 0.95 |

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

## Performance results

| Test setting | Value |
| --- | --- |
| Dataset | 20 ATOM source and documentation prompts, three rounds |
| Input / output | 8193–8195 actual input / 1024 output tokens |
| Requests / concurrency | 60 / 1, with one excluded warmup |
| Sampling | Temperature 0; `ignore_eos=true`; prefix cache disabled |
| Output throughput | 223.44 tok/s over the full measured window |
| Output verification | 60 of 60 outputs match the reference |

[Result metrics](native-atom-short-results.csv) include TTFT, TPOT, end-to-end
latency and output throughput.

[Back to MI308X](../README.md)
