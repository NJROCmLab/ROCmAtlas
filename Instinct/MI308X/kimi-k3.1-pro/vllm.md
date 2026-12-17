# Kimi-K3.1-Pro — vLLM on MI308X

**Configuration** · Two nodes · TP8 × PP2 · INT4 experts · DSpark 3 · 1,048,576-token context · 256 scheduler slots

## Environment

| Component | Tested configuration |
| --- | --- |
| Compute | 2 hosts with 8 AMD Instinct MI308X GPUs each, gfx942, 80 active CUs and about 192 GiB per GPU. Dual EPYC 9654 per host. TP stays within each host. PP crosses hosts. |
| Network | Four 400 Gb/s RoCE Ethernet ports per host. One routable control interface and four active RDMA ports. |
| System | Ubuntu 24.04.4 LTS, kernels 6.8.0-147-generic and 6.8.0-149-generic, amdgpu 7.1.3.31500000, Docker 29.3.1 |
| Runtime | ROCm 10.0.0, PyTorch 2.13.0+rocm10.0.0, vLLM 0.0.0+mum.f5926fb, Triton 3.8.0+git669b31ac, FlyDSL 0.4.0 |
| Weights | [Kimi-K3.1-Pro](https://modelscope.cn/models/moonshotai/Kimi-K3.1-Pro) and [Kimi-K3.1-Pro-DSpark](https://modelscope.cn/models/Inferact/Kimi-K3.1-Pro-DSpark). Both directories are mounted read-only on both hosts. Supply the weights separately. |
| Precision | MXFP4 expert checkpoint converted to signed INT4 groups of 32, BF16 activations, fp8_ds_mla target cache, automatic draft cache dtype |
| Serving | 1,792 batched tokens, prefix caching, GPU memory fraction 0.87, three probabilistic draft tokens, block rejection sampling |
| Docker Hub index digest | `sha256:9b91de7cd43a6e5acd10e43c54ecc8494556a842874c714e31b4f19139574f8e` |
| Linux amd64 manifest | `sha256:4819bb780763bc6324036b3a342d6d36abe278d6438f0aa2d15ac9eda6c7cdfb` |
| Image config ID | `sha256:3ceef269dc811e9b4ebf4791e664f02305c801a44e8e7f736aab2254f0034795` |

The image includes the MI308X expert kernels, BF16 tuning table, cache and graph scheduling changes, and DSpark sampling changes. Docker with the containerd image store may show the index digest as its local image ID.

## Pull on both hosts

```bash
docker pull docker.io/rocmatlas/rocm_vllm:gfx942-vllm-kimi-k3.1-pro-c16-20261217
```

## Prepare both hosts

Use a trusted, isolated cluster network. Permit the two hosts to reach each other for distributed rendezvous and dynamic worker connections. The API listens on loopback on rank 0. Verify the device names, GID type and traffic class against your fabric. The example assumes GID index 3 and traffic class 162. Use the same checkpoint revisions on both hosts. The following download commands use the ModelScope CLI and the recorded revision pins.

```bash
export MODEL=/models/Kimi-K3.1-Pro
export DRAFT=/models/Kimi-K3.1-Pro-DSpark
modelscope download --model moonshotai/Kimi-K3.1-Pro --revision 504a9051531552d2c42a1d3ca59fef9867753e3e --local_dir "$MODEL"
modelscope download --model Inferact/Kimi-K3.1-Pro-DSpark --revision 07cd878e5188922c26b6f7a026f0da063fe084d8 --local_dir "$DRAFT"
rocminfo | grep gfx942
rdma link show
ip -br addr
export MASTER_ADDR=192.0.2.10 IFACE=bond0
export HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
# On the API host
export RANK=0 HOST_IP="$MASTER_ADDR"
# On the second host use this instead
# export RANK=1 HOST_IP=192.0.2.11
```

## Launch

Replace the example addresses. Save the following block as `launch.sh`. Run `bash launch.sh` on rank 0 and immediately on rank 1. The image entrypoint is `vllm`.

```bash
#!/usr/bin/env bash
set -euo pipefail
: "${RANK:?Use 0 on the API node or 1 on the headless node}"
: "${MASTER_ADDR:?Set the API node IP on both hosts}"
: "${HOST_IP:?Set the local host IP}"
: "${MODEL:?Set the absolute Kimi-K3.1-Pro directory}"
: "${DRAFT:?Set the absolute Kimi-K3.1-Pro-DSpark directory}"
IFACE=${IFACE:-bond0}
HCA=${HCA:-mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1}
case "$RANK" in
  0) test "$HOST_IP" = "$MASTER_ADDR"
     endpoint=(--host 127.0.0.1 --port 18080) ;;
  1) test "$HOST_IP" != "$MASTER_ADDR"
     endpoint=(--headless) ;;
  *) exit 2 ;;
esac
test -s "$MODEL/config.json" && test -s "$DRAFT/config.json" || exit 2
IMAGE=docker.io/rocmatlas/rocm_vllm:gfx942-vllm-kimi-k3.1-pro-c16-20261217
docker image inspect "$IMAGE" --format '{{.Id}} {{range .RepoDigests}}{{println .}}{{end}}' | grep -F sha256:9b91de7cd43a6e5acd10e43c54ecc8494556a842874c714e31b4f19139574f8e >/dev/null || docker image inspect "$IMAGE" --format '{{.Id}}' | grep -Fxq sha256:3ceef269dc811e9b4ebf4791e664f02305c801a44e8e7f736aab2254f0034795
docker run -d --pull never --name "kimi-k31-c16-r$RANK" \
  --network host --ipc host --device /dev/kfd --device /dev/dri \
  --device /dev/infiniband --group-add video --cap-add IPC_LOCK \
  --ulimit memlock=-1 --security-opt seccomp=unconfined \
  --mount "type=bind,src=$MODEL,dst=/model,readonly" \
  --mount "type=bind,src=$DRAFT,dst=/draft,readonly" \
  --mount type=volume,src=k31-c16-comgr,dst=/root/.cache/comgr \
  --mount type=volume,src=k31-c16-inductor,dst=/tmp/torchinductor_root \
  -e "VLLM_USE_BREAKABLE_CUDAGRAPH=1" \
  -e "FLYDSL_RUNTIME_CACHE_DIR=/tmp/k3lut3" \
  -e "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1" \
  -e "NCCL_IB_DISABLE=0" \
  -e "NCCL_DEBUG=INFO" \
  -e "NCCL_DEBUG_SUBSYS=INIT,NET" \
  -e "HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" \
  -e "OMP_NUM_THREADS=1" \
  -e "HF_HUB_OFFLINE=1" \
  -e "TRANSFORMERS_OFFLINE=1" \
  -e "VLLM_ROCM_USE_AITER=1" \
  -e "VLLM_ROCM_USE_AITER_FP4BMM=0" \
  -e "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE" \
  -e "VLLM_WORKER_MULTIPROC_METHOD=spawn" \
  -e "VLLM_ENGINE_READY_TIMEOUT_S=3600" \
  -e "VLLM_HOST_IP=$HOST_IP" \
  -e "GLOO_SOCKET_IFNAME=$IFACE" \
  -e "NCCL_SOCKET_IFNAME=$IFACE" \
  -e "NCCL_IB_HCA==$HCA" \
  -e "NCCL_IB_GID_INDEX=${GID_INDEX:-3}" \
  -e "NCCL_IB_TC=${TRAFFIC_CLASS:-162}" \
  "$IMAGE" serve /model \
  --served-model-name Kimi-K3.1-Pro \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-batch-sharded-sampling \
  --pipeline-parallel-size 2 \
  --nnodes 2 \
  --node-rank "$RANK" \
  --master-addr "$MASTER_ADDR" \
  --master-port 29552 \
  --distributed-executor-backend mp \
  --quantization-config '{"moe":{"weight":"int4_per_group_32"}}' \
  --kv-cache-dtype fp8_ds_mla \
  --gpu-memory-utilization 0.87 \
  --max-model-len 1048576 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 1792 \
  --enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,96,128,160,192,224,256,288,320,352,384,416,448,480,512,544,576,608,640,672,704,736,768,800,832,864,896,928,960,992,1024]}' \
  --mm-encoder-tp-mode data \
  --reasoning-parser kimi_k3 \
  --tool-call-parser kimi_k3 \
  --enable-auto-tool-choice \
  "${endpoint[@]}" \
  --mamba-cache-mode align \
  --enable-prompt-tokens-details \
  --speculative-config '{"method":"dspark","model":"/draft","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"auto","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --cudagraph-metrics
```

## Readiness and functional check

Watch both logs during model loading and graph capture. Run the HTTP checks on rank 0.

```bash
docker logs --tail 50 "kimi-k31-c16-r$RANK"
curl -fsS --retry 180 --retry-delay 5 --retry-connrefused http://127.0.0.1:18080/health
curl -fsS http://127.0.0.1:18080/v1/models
curl -fsS http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Kimi-K3.1-Pro","messages":[{"role":"user","content":"What is 7 times 8?"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```


## Performance and validation

The [results CSV](vllm-results.csv) reports the arithmetic mean of the two warm runs. A non-streaming Python client measured 256 distinct ShareGPT first human turns in each run on 2026-12-17. The run used 16 concurrent requests and a 1,024-token generation cap. Inputs ranged from 991 to 1,057 tokens, averaging 1,023.83. Thinking was disabled. Sampling used temperature 0.6, top-p 0.95, repetition penalty 1.08 and natural EOS. Each request used seed 20261215 plus its zero-based index.

| Prefix state | Output tokens | Wall seconds | Output tok/s | Natural stops | Cached input tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold with shared prefixes | 169532 | 375.887276 | 451.018 | 177 | 2976 / 262100 |
| Warm 1 | 165261 | 280.759058 | 588.622 | 180 | 251968 / 262100 |
| Warm 2 | 168686 | 287.196042 | 587.355 | 163 | 251968 / 262100 |

The two warm runs produced 333,947 completion tokens in 567.9551 seconds, or **587.98 output tok/s** pooled. The client clock spans dispatch through the final response, including waiting, prefill and the tail. Tokens come from validated API usage, including model control tokens. Warm responses averaged 652.24 tokens. Prefix hits covered 96.13% of input tokens across 254 of 256 requests per warm run. The cold pass populated the cache. No preemptions or empty responses occurred. Five duplicate response texts appeared in each warm run. Repeated 8-gram fractions were 3.00% and 2.51%. No task accuracy score was measured. Mean TTFT comes from the server histogram sum delta divided by request count. Blank CSV fields were not reported by this client.

Measurements used the same optimized runtime files mounted into the serving image. All 26 files were compared byte for byte on both hosts and then embedded in the published image. The timing runs preceded packaging. They do not establish performance on new hosts or at other context lengths.

### Reproduce the workload

Run on rank 0 in an empty working directory with Python 3.12, the exported MODEL path and an authorized copy of ShareGPT_V3_unfiltered_cleaned_split.json. The source SHA-256 is `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`. Keep results private because the client saves responses. The original run included 16 salted warmup prompts capped at 32 tokens and separate unscored next-token checks. The commands below reproduce the prompt selection and timed passes. Start with a fresh service for the cold pass and keep it running for both warm passes.

```bash
python3 -m pip install aiohttp orjson tiktoken
export SHAREGPT="$PWD/ShareGPT_V3_unfiltered_cleaned_split.json"
cat > data.py <<'PYTHON'
import os
import json,orjson,random,sys,hashlib,collections,tiktoken,ast
from pathlib import Path
from tiktoken.load import load_tiktoken_bpe
m=Path(os.environ['MODEL'])
src=Path(os.environ.get('SHAREGPT','ShareGPT_V3_unfiltered_cleaned_split.json'))
pat=next(n.value.args[0] for n in ast.walk(ast.parse((m/'tokenization_kimi.py').read_text())) if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='pat_str')
enc=tiktoken.Encoding(name='kimi',pat_str='|'.join(ast.literal_eval(pat)),mergeable_ranks=load_tiktoken_bpe(str(m/'tiktoken.model')),special_tokens={})
if __name__=='__main__':
 raw=src.read_bytes();print(hashlib.sha256(raw).hexdigest(),flush=True)
 rows=orjson.loads(raw);random.Random(20261215).shuffle(rows)
 print(len(rows),max(len(r['conversations'][0]['value']) for r in rows if r['conversations']),flush=True)
 seen=set();out=[]
 for r in rows:
  if not r['conversations'] or r['conversations'][0]['from']!='human':continue
  t=r['conversations'][0]['value'].strip()
  if not t or t in seen or '<|' in t or 'http' in t and len(t)<90:continue
  seen.add(t)
  if len(t)<100:continue
  ids=enc.encode_ordinary(t)
  if len(ids)<170:continue
  out.append((r['id'],len(ids),t))
 Path('questions.json').write_bytes(orjson.dumps(out))
 print(len(out),sorted([x[1] for x in out])[-20:]);print([sum(abs(x[1]-k)<=k*.04 for x in out) for k in [256,1024,2048,15360]])

PYTHON
cat > client.py <<'PYTHON'
import asyncio,aiohttp,random,json,time,sys,hashlib,statistics,orjson,collections,os
from pathlib import Path
from data import enc
os.umask(0o077)
url='http://127.0.0.1:18080'; model='Kimi-K3.1-Pro'
label=sys.argv[1];n,goal,k=map(int,sys.argv[2:5]);src=sys.argv[5] if len(sys.argv)>5 else 'questions.json'
def sha(b):return hashlib.sha256(b).hexdigest()
def repeat(x,n=8):
 a=[tuple(x[i:i+n]) for i in range(len(x)-n+1)]
 return len(a)-len(set(a)),len(a),max(collections.Counter(a).values(),default=0)
async def main():
 async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=16,force_close=True),timeout=aiohttp.ClientTimeout(total=3600)) as s:
  async def metrics(ext):
   async with s.get(url+'/metrics') as r:Path(label+'.'+ext).write_bytes(await r.read())
  async def tok(t):
   async with s.post(url+'/tokenize',json=dict(model=model,messages=[dict(role='user',content=t)],add_generation_prompt=True,chat_template_kwargs=dict(enable_thinking=False))) as r:return (await r.json())['tokens']
  ref=await tok('Hello');assert enc.encode_ordinary('Hello')==[ref[7]]
  data=orjson.loads(Path(src).read_bytes())
  if src=='questions.json':data.sort(key=lambda a:abs(a[1]+len(ref)-1-goal))
  prompts=[];seen=set()
  for id,l,t in data:
   if src=='questions.json' and abs(l+len(ref)-1-goal)>goal*.1:break
   if id in seen:continue
   ids=ref[:7]+enc.encode_ordinary(t)+ref[8:] if isinstance(t,str) else t
   if src=='questions.json' and repeat(ids)[0]>.2*len(ids):continue
   if not prompts and isinstance(t,str):assert ids==await tok(t)
   prompts.append((id,ids));seen.add(id)
   if len(prompts)>=n:break
  assert len(prompts)==n,len(prompts)
  assert len({sha(orjson.dumps(p)) for _,p in prompts})==n
  payloads=[orjson.dumps(dict(model=model,**({"cache_salt":f"warmup-{i}"} if label=="warmup" else {}),prompt=p,max_tokens=k,temperature=.6,top_p=.95,repetition_penalty=1.08,stream=False,return_token_ids=True,seed=20261215+i)) for i,(_,p) in enumerate(prompts)]
  print(label,n,min(len(p) for _,p in prompts),max(len(p) for _,p in prompts),time.ctime(),flush=True)
  await metrics('before')
  limit=asyncio.BoundedSemaphore(16)
  async def one(i):
   async with limit:
    launched=time.monotonic()-start
    response=await send(i)
    response['launched']=launched
    response['latency']=response['seconds']-launched
    return response
  async def send(i):
   async with s.post(url+'/v1/completions',data=payloads[i],headers={'Content-Type':'application/json'}) as r:
    if r.status!=200:raise RuntimeError((await r.text())[:180])
    j=await r.json();dt=time.monotonic()-start;c=j['choices'][0];u=j['usage'];a=c['token_ids']
    assert u['prompt_tokens']==len(prompts[i][1]) and 0<u['completion_tokens']<=k and len(a)==u['completion_tokens'] and c['finish_reason'] in ('length','stop'),(u,len(a))
    return dict(id=prompts[i][0],seconds=dt,usage=u,finish=c['finish_reason'],ids=a,text=c['text'],digest=sha(payloads[i]))
  start=time.monotonic()
  rows=await asyncio.gather(*(one(i) for i in range(n)),return_exceptions=True)
  dt=time.monotonic()-start
  await metrics('after')
  errors=[str(x)[:300] for x in rows if isinstance(x,BaseException)]
  rows=[x for x in rows if isinstance(x,dict)]
  Path(label+'.raw').write_bytes(orjson.dumps(rows))
  if errors:raise ValueError(len(errors),errors[:2])
  hits=[(x['usage'].get('prompt_tokens_details') or {}).get('cached_tokens',0) for x in rows]
  lens=[len(x['ids']) for x in rows];inp=sum(x['usage']['prompt_tokens'] for x in rows);rep=[repeat(x['ids']) for x in rows]
  assert all(0<=h<r["usage"]["prompt_tokens"] for h,r in zip(hits,rows))
  d=dict(label=label,n=n,input_avg=inp/n,output_avg=sum(lens)/n,cap=k,actual=sum(lens),seconds=dt,tps=sum(lens)/dt,uncached_input_tps=(inp-sum(hits))/dt,stop=sum(x['finish']=='stop' for x in rows),cached=sum(hits),hit_rate=sum(hits)/inp,hit_requests=sum(h>0 for h in hits),cache_min=min(hits),cache_max=max(hits),rep8=sum(x[0] for x in rep)/max(1,sum(x[1] for x in rep)),max8=max(x[2] for x in rep),dupe=n-len(set(x['text'] for x in rows)),p95=sorted(x['latency'] for x in rows)[int(.95*n)])
  print(d,flush=True);Path(label+'.json').write_text(json.dumps(d,indent=2))
asyncio.run(main())

PYTHON

python3 data.py
python3 client.py warmup 16 1024 32
for phase in cold hot repeat
do
  python3 client.py "$phase" 256 1024 1024
done
```

## Troubleshooting

If initialization stalls, check both rank logs, route selection, reachability of TCP 29552 and RDMA GID mappings. Verify that no other jobs occupy the selected GPUs. Check the image with the following command on each host.

```bash
docker run --rm --network none --entrypoint sha256sum docker.io/rocmatlas/rocm_vllm:gfx942-vllm-kimi-k3.1-pro-c16-20261217 --quiet -c /opt/kimi-release/optimized.sha256
```

The 256 slots are a scheduling limit. KV capacity depends on the active sequence lengths. The 1M context setting does not guarantee that 256 simultaneous full-length requests will fit. Allow several minutes for first startup. To stop this deployment, run `docker stop "kimi-k31-c16-r$RANK"` on each host. Use `docker start` for the same containers on subsequent starts.
