#!/usr/bin/env python3
"""Export three-round means of metrics returned by vllm bench serve."""
import argparse
import csv
import json
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--results-dir', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
metrics = {
    'mean_ttft_ms': 'mean_ttft_ms', 'p99_ttft_ms': 'p99_ttft_ms',
    'mean_tpot_ms': 'mean_tpot_ms', 'p99_tpot_ms': 'p99_tpot_ms',
    'mean_itl_ms': 'mean_itl_ms', 'p99_itl_ms': 'p99_itl_ms',
    'mean_e2e_ms': 'mean_e2el_ms', 'p99_e2e_ms': 'p99_e2el_ms',
    'output_throughput_tok_s': 'output_throughput',
    'total_throughput_tok_s': 'total_token_throughput',
}
requests = {'1k': (8, 8, 16, 32, 32), '8k': (5, 8, 8, 16, 32),
            '32k': (1, 4, 8, 16, 32), '128k': (1, 4, 8, 16, 32),
            '1m': (1, 4, 8, 16, 32)}
rows = []
for shape, nominal in (('1k', 1000), ('8k', 8000), ('32k', 32000),
                       ('128k', 128000), ('1m', 1048305)):
    for concurrency, expected in zip((1, 4, 8, 16, 32), requests[shape]):
        paths = [args.results_dir / f'{shape}-c{concurrency}-r{r}.json' for r in (1, 2, 3)]
        if not all(path.is_file() for path in paths):
            continue
        runs = [json.loads(path.read_text()) for path in paths]
        assert all(r['completed'] == expected and r['failed'] == 0 for r in runs)
        assert len({r['completed'] for r in runs}) == 1
        row = {'input_length': nominal, 'target_output_length': 256 if shape == '1m' else 1024,
               'concurrency': concurrency}
        for column, source in metrics.items():
            row[column] = round(statistics.mean(r[source] for r in runs), 6)
        rows.append(row)
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('w', newline='') as output:
    writer = csv.DictWriter(output, fieldnames=['input_length', 'target_output_length', 'concurrency', *metrics], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print(f'Exported {len(rows)} completed scenarios')
