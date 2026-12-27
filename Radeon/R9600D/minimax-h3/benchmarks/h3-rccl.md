# RCCL on R9600D | From AllToAll latency to time to first video

**The preferred transport depends on the timing boundary.** In three runs per configuration, disabling P2P reduced the median ready-service request by 7.439 s. Median time from process launch to a complete MP4 increased by 2.351 s. The default setting produced the fastest single request at 91.147 s. Keep both transport settings in a reproduction and avoid a global override.

[Six first requests](h3-p2p-results.csv) · [Case index](h3-optimization.md)

## 1. Isolate the collective

On 2026-12-11 we used 16 Radeon AI PRO R9600D GPUs, one process, BF16 and out-of-place AllToAll. Each rank sent 1 MiB total, including 64 KiB per peer. ROCm 10.2.0, rccl-tests 2.18.3 (6b0e43f, header code 23004), runtime RCCL 2.32.3 (2a0e6e6). Report the **loaded runtime** separately from the benchmark build.

| P2P | Round means (µs) | Median (µs) |
| --- | --- | ---: |
| Default | 2080.11, 2110.26, 2095.38 | 2095.38 |
| Disabled | 234.63, 232.70, 242.32 | 234.63 |

Reproduction command for an idle allocation with 16 visible GPUs and [rccl-tests](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl-tests) on PATH. Preserve the same visibility, order and CPU placement in both groups.

```bash
(
  unset NCCL_P2P_DISABLE
  export NCCL_DEBUG=WARN
  for i in 1 2 3; do
    alltoall_perf -g 16 -b 1M -e 1M -f 2 -d bfloat16 -w 20 -n 30 -c 1 -T 35
    NCCL_P2P_DISABLE=1 alltoall_perf -g 16 -b 1M -e 1M -f 2 -d bfloat16 -w 20 -n 30 -c 1 -T 35
  done
)
```

Read the out-of-place column and verify error counts. The ratio of medians is **8.93×**. This test exercises a single collective and size. H3 uses several group sizes and collective types.

## 2. Repeat the actual application

The application used **RCCL 2.30.4 (6b0e43f)** in the inference runtime. The two experiments therefore differ in both workload and library version. The six launches used the same server command except for P2P policy, the same railway prompt and first frame, seed 1101, 1344 × 768, 124 frames at 24 fps, 20 scheduled steps, TP4 × Ring4. All 16 ranks recorded the same ten cache-reuse indices across the six requests. All six files passed media checks.

Run one request per fresh server with no generation warmup. Alternate in the recorded order A B B A A B, where A leaves `NCCL_P2P_DISABLE` unset and B sets it to `1` before service startup. Logs showed P2P/IPC for A and SHM/direct/direct for B. Capture both the server's readiness signal and the full client response.

| Median seconds | Default | P2P disabled |
| --- | ---: | ---: |
| Launch to ready | 174.881 | 182.708 |
| DiT loop, rank 0 | 89.571 | 79.853 |
| First request through MP4 | 107.414 | 99.976 |
| Launch through MP4, continuous clock | 277.825 | 280.177 |

Startup ends at the first successful `GET /v1/models`, polled every 0.5 s. DiT uses the host monotonic timer around the denoising loop including scheduler and cache, with no added GPU synchronization. The CSV also reports the slowest rank. The first request covers POST through the complete body. The continuous launch clock includes client setup gaps. Calculate its median directly from paired observations. Adding group medians gives a different statistic.

## 3. What an RCCL performance report still needs

Repeat both tests against one [RCCL](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl) build. Record the topology by PCIe hop count and NUMA group, runtime version, peer access, rank placement, chosen transport and channel counts. Remove device identifiers and hostnames. Sweep actual TP4 AllReduce and Ring4 AllGather message sizes, trace copy overlap, separate validation from timing, and alternate enough launches to describe variance. The current data support a transport sensitivity report. They do not establish a library regression.

A separate 2026-12-09 TP8 × Ring2 Pika probe on all 16 devices measured median per-rank TP8 AllReduce algorithm bandwidth of 5.81 / 6.06 GB/s at 4 / 32 MiB and Ring2 AllGather peer-payload bandwidth of 6.87 / 7.06 GB/s. The same probe reported 14.18 TFLOP/s for BF16 MM (4096, 5376, 2688) and 581.09 GB/s for a 64 MiB device copy counting both read and write. These are workload-specific measurements with different byte conventions. Do not substitute them for peak specifications or TP4 transport measurements.
