# R9600D

Deployment and optimization methods for AMD Radeon AI PRO R9600D. Each model has
a separate directory directly under `Radeon/R9600D/`.

## Models

| Model | Deployment method | Results |
| --- | --- | --- |
| [MiniMax-H3](minimax-h3/) | [LightX2V, 2/4/8/16 GPUs](minimax-h3/lightx2v.md) | [CSV](minimax-h3/lightx2v-results.csv): 8-case matrix, 16 formal requests |

Add other R9600D models alongside `minimax-h3/`. Keep deployment guides and
result CSVs inside the corresponding model directory.

## Troubleshooting

- [MES pipe 1 TLB invalidation and G16 false stop](troubleshooting/mes-pipe1/mes-pipe1-tlb-completion.md), with [validation results](troubleshooting/mes-pipe1/mes-pipe1-tlb-completion-results.csv).

[Back to Radeon](../README.md)
