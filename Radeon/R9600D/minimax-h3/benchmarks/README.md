# MiniMax-H3 benchmarks on R9600D

[Run the two 45-second recipes](../README.md) · [Selected prompts](../h3-45s-requests.json) · [Production ledger](../h3-45s-timings.csv)

| Study | Records | What the table measures |
| --- | ---: | --- |
| [Serving](h3-inference.md) | [36](h3-serving-results.csv) | Railway first requests on 2, 4, 8 and 16 GPUs at 480p |
| [Scene checks](h3-inference.md) | [90](h3-scenes-results.csv) | Ten scenes, three profiles and three fresh services per scene and profile |
| [Long-form inference](h3-inference.md) | [18](h3-shots-results.csv) | Nine original shots per film, including the first boat ending |
| [LightX2V](h3-lightx2v.md) | [12](h3-sla-results.csv) | Four-step sparse attention and CPU affinity trials |

[Fresh weather replays with the sanitized image](weather-replay.md) · [Stage timings](weather-replay.csv) · [Validation records](weather-replay.json)

**Timing boundary.** The 426.374 s weather result starts with the first request on a ready service and ends at raw assembly. Startup took 87.041 s. The bilingual export and manual revisions have separate timestamps. The production ledger adds the replacement boat ending as a nineteenth record.

From the repository root, run `python3 Radeon/R9600D/troubleshooting/h3-check.py` to check the published tables. For GPU diagnostics see the [Conv3d probe](../../troubleshooting/h3-first-frame.md) and [RCCL tests](../../troubleshooting/h3-rccl.md).
