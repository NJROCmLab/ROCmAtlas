#!/usr/bin/env python3
"""Export aggregate Qwen4 measurements from the retained benchmark JSON files.

Dataset samples and generated text stay outside the repository. This script
requires the original benchmark result directories; it does not generate data.
"""
import argparse,csv,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--scenarios',type=Path,required=True);p.add_argument('--long',type=Path,required=True);p.add_argument('--warm-long',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
sources=[('isolated_prefix_cache',a.scenarios/'cold'),('prefix_cache_reuse_allowed',a.scenarios),('isolated_prefix_cache',a.long/'multicontext'),('prefix_cache_reuse_allowed',a.warm_long)]
columns=['configuration','measurement_date','input_shape','input_tokens_mean','input_tokens_min','input_tokens_max','output_budget','concurrency','round','requests','unique_prompts','successful_requests','failures','natural_stops','length_stops','completion_tokens','wall_time_s','output_throughput_tok_s','mean_ttft_ms','p50_ttft_ms','mean_tpot_ms','p50_tpot_ms','mean_e2e_ms','p50_e2e_ms','cache_policy','dataset_selection_sha256','source_file','validation_scope']
records=[]
for cache,folder in sources:
 for f in sorted(folder.glob('*-r[123].json')):
  j=json.loads(f.read_text());s=j['summary'];rows=j['rows'];ok=[r for r in rows if 'error' not in r];assert len(rows)==s['n'] and len(ok)==s['success'] and len(rows)-len(ok)==s['errors'];assert s['output_tokens']==sum(r['usage']['completion_tokens'] for r in ok);assert s['prompt_tokens']==sum(r['usage']['prompt_tokens'] for r in ok)
  lat=[r['elapsed_s']*1000 for r in ok];tokens=[r['usage']['prompt_tokens'] for r in ok];finish=s['finishes']
  records.append({'configuration':'gfx942-aiter-moe-hc-mtp1','measurement_date':'2026-12-08','input_shape':s['shape'],'input_tokens_mean':round(statistics.mean(tokens),3),'input_tokens_min':min(tokens),'input_tokens_max':max(tokens),'output_budget':1024,'concurrency':s['concurrency'],'round':s['repetition'],'requests':s['n'],'unique_prompts':s['unique_prompts'],'successful_requests':s['success'],'failures':s['errors'],'natural_stops':finish.get('stop',0),'length_stops':finish.get('length',0),'completion_tokens':s['output_tokens'],'wall_time_s':round(s['wall_s'],6),'output_throughput_tok_s':round(s['output_tok_s'],6),'mean_e2e_ms':round(statistics.mean(lat),3),'p50_e2e_ms':round(statistics.median(lat),3),'cache_policy':cache,'dataset_selection_sha256':s['sample_dataset_sha256'],'source_file':f.name,'validation_scope':'real_sharegpt_eos_honored_non_streaming'})
assert len(records)==108, f'expected 108 measured rounds, got {len(records)}'
records.sort(key=lambda r:(r['cache_policy'],{'1k':1,'8k':2,'32k':3,'128k':4}[r['input_shape']],r['concurrency'],r['round']))
with (a.output/'vllm-results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=columns,lineterminator="\n");w.writeheader();w.writerows(records)
cols=['configuration','measurement_date','round','input_tokens','output_budget','output_tokens','time_to_first_content_ms','total_e2e_ms','finish_reason','retrieval_correct','retrieval_total','prompt_sha256','cache_policy','validation_scope']
with (a.output/'vllm-1m-results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=cols,lineterminator="\n");w.writeheader()
 for i in (1,2,3):
  j=json.loads((a.long/f'1m-c1-cold-r{i}.json').read_text());assert j['all_correct'] and j['done'] and j['finish_reason']=='stop';w.writerow({'configuration':'gfx942-aiter-moe-hc-mtp1','measurement_date':'2026-12-08','round':i,'input_tokens':j['usage']['prompt_tokens'],'output_budget':j['max_tokens'],'output_tokens':j['usage']['completion_tokens'],'time_to_first_content_ms':round(j['ttft_s']*1000,3),'total_e2e_ms':round(j['total_s']*1000,3),'finish_reason':j['finish_reason'],'retrieval_correct':sum(j['matched']),'retrieval_total':len(j['matched']),'prompt_sha256':j['prompt_sha256'],'cache_policy':'isolated_prefix_cache','validation_scope':'single_1m_real_dataset_short_retrieval_only'})
print(f'exported {len(records)} aggregate rounds and 3 one-million-token rows')
