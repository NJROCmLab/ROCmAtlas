# R9600D

Deployment and optimization methods for AMD Radeon AI PRO R9600D. Each model has
a separate directory directly under `Radeon/R9600D/`.

## Models

| Model | Deployment method | Results |
| --- | --- | --- |
| [MiniMax-H3](minimax-h3/) | [LightX2V · BF16/FP16 · TP2/SP1, TP2/SP2, TP4/SP2, TP8/SP2](minimax-h3/lightx2v.md) | [CSV](minimax-h3/lightx2v-results.csv): 8-case matrix, 16 formal requests |

Add other R9600D models alongside `minimax-h3/`. Keep deployment guides and
result CSVs inside the corresponding model directory.

## Troubleshooting

- [MiniMax-H3 performance, quality and upstream contribution map](troubleshooting/h3-optimization.md) · [First-frame Conv3d probe](troubleshooting/h3-first-frame.md) · [RCCL](troubleshooting/h3-rccl.md) · [LightX2V SLA](troubleshooting/h3-lightx2v.md) · [Video inference](troubleshooting/h3-inference.md)
- [MES pipe 1 TLB invalidation and G16 false stop](troubleshooting/mes-pipe1/mes-pipe1-tlb-completion.md), with [validation results](troubleshooting/mes-pipe1/mes-pipe1-tlb-completion-results.csv).

[Back to Radeon](../README.md)
