#!/usr/bin/env python3
"""Rebuild benchmark-record CSV from archived sources using the CPU only.
No source scripts are executed and no service is contacted. Records refer to
artifacts, not necessarily independent runs: mirrored log/JSON evidence may overlap.
"""
from pathlib import Path
import argparse, collections, csv, hashlib, json, re
ROOT = Path(__file__).resolve().parents[1]
METRICS=['output_throughput','total_throughput']+[f'{s}_{m}_ms' for m in ['ttft','tpot','itl','e2e'] for s in ['mean','p50','p95','p99']]
FIELDS=['campaign','source','sha256','evidence_form','status','requested_isl','requested_osl','concurrency','num_prompts','successful','failed','length_evidence','observed_input_len_mode','observed_input_tokens_per_request','failed_evidence','date','model','request_rate','warmups','accept_length','acceptance_rate','acceptance_rate_unit']+METRICS
rows=[]
def new(p,campaign,form):
 return dict.fromkeys(FIELDS,None)|{'campaign':campaign,'source':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'evidence_form':form,'model':'GLM-5.2-FP8'}
def complete(row):
 if row['successful'] is not None and row['num_prompts'] is not None:
  row['failed']=int(row['num_prompts'])-int(row['successful']);row['failed_evidence']='num_prompts - successful'
 row['status']='complete' if row['failed']==0 else ('failed' if row['successful']==0 else ('partial' if row['failed'] is not None else 'unknown'))
 if row['successful'] is None:row['status']='incomplete_no_summary'
 rows.append(row)
def parse_log(p,campaign):
 t=p.read_text(errors='replace');r=new(p,campaign,'benchmark_log')
 for dst,key in [('requested_isl','random_input_len'),('requested_osl','random_output_len'),('concurrency','max_concurrency'),('num_prompts','num_prompts'),('warmups','num_warmups')]:
  m=re.search(r'\b'+key+r'=(\d+)',t)
  if m:r[dst]=int(m[1])
 r['length_evidence']='benchmark Namespace random_input_len/random_output_len';r['acceptance_rate_unit']='percent'
 m=re.search(r'Successful requests:\s*(\d+)',t)
 if m:r['successful']=int(m[1])
 m=re.search(r'\brequest_rate=([^,\)]+)',t)
 if m:r['request_rate']=m[1]
 labels={'output_throughput':'Output token throughput (tok/s)','total_throughput':'Total Token throughput (tok/s)','accept_length':'Accept length','acceptance_rate':'Acceptance rate (%)'}
 for kind,src in [('ttft','TTFT'),('tpot','TPOT'),('itl','ITL'),('e2e','E2EL')]:
  for dest,raw in [('mean','Mean'),('p50','Median'),('p95','P95'),('p99','P99')]:labels[f'{dest}_{kind}_ms']=f'{raw} {src} (ms)'
 for dst,label in labels.items():
  m=re.search(re.escape(label)+r':\s*([^\s]+)',t)
  if m:r[dst]=m[1]
 # Log accepts percent, JSON accepts fraction. Normalize fraction in separate report only;
 # the source unit remains explicit here via evidence_form.
 complete(r)
def parse_json(p,campaign):
 j=json.load(p.open());r=new(p,campaign,'benchmark_json');r['acceptance_rate_unit']='fraction'
 if j.get('model_id')!='GLM-5.2-FP8':raise ValueError('Unexpected model '+p.relative_to(ROOT).as_posix())
 for dst,key in [('concurrency','max_concurrency'),('num_prompts','num_prompts'),('successful','completed'),('date','date'),('model','model_id'),('request_rate','request_rate'),('accept_length','accept_length'),('acceptance_rate','acceptance_rate'),('output_throughput','output_throughput'),('total_throughput','total_token_throughput')]:r[dst]=j.get(key)
 m=re.search(r'isl(\d+)_osl(\d+)',p.name)
 if m:r['requested_isl'],r['requested_osl']=map(int,m.groups());r['length_evidence']='explicit JSON filename'
 else:
  r['length_evidence']='requested ISL/OSL absent from JSON; observed input lengths reported separately'
 vals=j.get('input_lens',[])
 if vals:r['observed_input_len_mode']=collections.Counter(vals).most_common(1)[0][0]
 if j.get('num_prompts'):r['observed_input_tokens_per_request']=j['total_input_tokens']/j['num_prompts']
 for kind,src in [('ttft','ttft'),('tpot','tpot'),('itl','itl'),('e2e','e2el')]:
  for dst,raw in [('mean','mean'),('p50','median'),('p95','p95'),('p99','p99')]:r[f'{dst}_{kind}_ms']=j.get(f'{raw}_{src}_ms')
 complete(r)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/all-benchmark-records.csv')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'results/source-manifest.json').read_text())
    for entry in manifest['files']:
        path = ROOT / entry['path']
        content = path.read_bytes()
        if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise ValueError('Source hash/size mismatch: ' + entry['path'])
        if not entry['path'].startswith('results/raw/'):
            continue
        if path.suffix == '.json' and content.strip():
            data = json.loads(content)
            if isinstance(data, dict) and data.get('model_id') == 'GLM-5.2-FP8':
                parse_json(path, entry['campaign'])
        elif path.suffix in ('.log', '.out'):
            text = content.decode(errors='replace')
            if text.count('Serving Benchmark Result') == 1 and re.search(r"model=['\"]GLM-5\.2-FP8['\"]", text):
                parse_log(path, entry['campaign'])
            elif entry['campaign'] == 'glm52_baseline_20260921_1652' and 'Namespace(' in text:
                parse_log(path, entry['campaign'])
                rows[-1]['status'] = 'incomplete'
        elif path.name in ('256k-rerun-181453-summary.csv', '256k-rerun-191533-summary.csv'):
            for item in csv.DictReader(content.decode('utf-8-sig').splitlines()):
                row = new(path, Path(item['result_file']).parent.name, 'failed_summary_stub')
                for dest, key in [('requested_isl', 'isl'), ('requested_osl', 'osl'), ('concurrency', 'concurrency'), ('num_prompts', 'num_prompts')]:
                    row[dest] = int(item[key])
                row['status'] = 'failed_no_metrics'
                row['length_evidence'] = 'Fail-only CSV; referenced JSON is unavailable'
                rows.append(row)
    fields = FIELDS
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'records': len(rows), 'status': dict(collections.Counter(row['status'] for row in rows)), 'output': str(args.output)}))

if __name__ == '__main__':
    main()
