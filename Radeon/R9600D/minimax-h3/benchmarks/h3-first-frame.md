# MiniMax-H3 on R9600D | Diagnose a first-frame Conv3d failure

**Start with the process environment.** On one Radeon AI PRO R9600D (gfx1201, 32 GB), FP32 Conv3d failed for both tested shapes when the image disabled both GEMM and Direct. Removing the two overrides restored the operation. This narrows an HTTP 500 investigation to a small test that needs neither model weights nor an inference server.

[Probe](h3-conv-probe.py) · [56 measurements](h3-conv-results.csv) · [Case index](h3-optimization.md)

## Reproduce the solver selection test

Tested 2026-12-26 on Ubuntu 24.04.4 LTS, kernel 6.17.0-42-generic, PyTorch 2.13.0+rocm10.0.0, reported HIP 7.15.26333, MIOpen headers 3.6.0. We used one idle device in isolated processes and the same runtime image as the earlier vLLM-Omni 0.34.0 experiments. This is a runtime diagnostic. Use a ROCm PyTorch environment with access to one GPU.

Run from this directory. The two negative controls may return exit status 1 on the affected build. Keep their JSON output. Launch each row in a fresh process so the backend reads the requested variables before initialization.

```bash
python h3-conv-probe.py --cpu-only
(
  unset MIOPEN_DEBUG_CONV_GEMM MIOPEN_DEBUG_CONV_DIRECT MIOPEN_FIND_MODE
  export MIOPEN_ENABLE_LOGGING_CMD=1
  for mode in default 1; do
    if [ "$mode" = 1 ]; then export MIOPEN_FIND_MODE=1; fi
    python h3-conv-probe.py
    MIOPEN_DEBUG_CONV_GEMM=0 MIOPEN_DEBUG_CONV_DIRECT=0 \
      python h3-conv-probe.py || echo "Inspect negative control"
  done
  unset MIOPEN_FIND_MODE
  for pair in "1 0" "0 1" "1 1"; do
    set -- $pair
    MIOPEN_DEBUG_CONV_GEMM=$1 MIOPEN_DEBUG_CONV_DIRECT=$2 python h3-conv-probe.py
  done
)
```

The probe seeds the CPU generator with 1101, pads one frame with two leading zero frames and uses FP32 weights and bias. Input NCDHW is `[1,3,3,S,S]` with `S=130,258`. Weights are `[128,3,3,3,3]`, stride and dilation are one, groups one, implicit padding zero. A CPU Conv3d supplies the reference. The probe checks every element with `rtol=atol=2e-5`, returning 1 for a runtime failure or mismatch. A missing ROCm device is a setup error.

| GEMM | Direct | Find mode | Enabled Conv3d passing / tested | Maximum absolute error on passes |
| --- | --- | --- | ---: | ---: |
| 0 | 0 | default and 1 | 0 / 8 | — |
| unset | unset | default and 1 | 8 / 8 | 1.20e-6 or less |
| 1 | 0 | default | 4 / 4 | 9.54e-7 or less |
| 0 | 1 | default | 4 / 4 | 9.54e-7 or less |
| 1 | 1 | default | 4 / 4 | 9.54e-7 or less |

Each mode includes two sizes with PyTorch benchmark off and on. Counts describe configurations, not independent latency trials. The other 28 rows check backend-disabled Conv3d and last-tap Conv2d, once per shape per process. All passed. The ROCm build exposes these flags via `torch.backends.cudnn.flags`. An enabled flag permits the backend. Use the driver log to establish the actual dispatch.

All eight errors were `miopenStatusUnknownError` with no suitable convolution algorithm. The runtime also warned about an unreadable gfx1201 find database. We did not isolate the database warning. Changing only the solver environment recovered both shapes. Enabling a family does not establish which specific solver ran.

## Separate the application workaround from the backend diagnosis

On 2026-12-05, the first-frame encoder failed before denoising on a two-GPU MiniMax-H3 Base FL2VA request. Local encoder and decoder changes plus a longer executor timeout later allowed one warmup and three formal requests to finish. All three formal MP4s had the same digest. Their times were 967.949, 967.499 and 967.082 s. The original 600 s executor timeout was a separate failure after encoding succeeded. Check the last completed stage before changing any timeout.

For a single real frame with exactly `Kt - 1` leading zero slices, temporal dilation one and one output time position, only the last kernel plane multiplies real data. Apply the original spatial padding policy and then `conv2d(frame, weight[:, :, -1], bias, ...)` with matching spatial stride, dilation and groups. In five checkpoint-weight tests the largest normalized RMSE was about 6.85e-7. Preserve the original path for multi-frame inputs, history, nonzero temporal padding modes and incompatible shapes. Test the fallback locally per module and avoid replacing a shared module's forward function at request time.

The December 26 environment-only recovery covers the **operator**. It has not been validated as a replacement for the full service patch. First repeat the probe with overrides absent, then exercise a full request on the target build, including video and audio decode. Keep explicit user policy intact.

## Upstream handoff

- [vLLM-Omni #12552](https://github.com/vllm-project/vllm-omni/pull/12552) discusses R9700 on the same architecture. Offer the R9600D matrix as independent hardware evidence. Check the [existing encoder fast path](https://github.com/vllm-project/vllm-omni/blob/0fa56eec5db90ae31381e66846b2b97e93421ab1/vllm_omni/diffusion/models/minimax_h3/vae_encoder_fastpath.py#L167-L204) before proposing another implementation.
- [MIOpen](https://github.com/ROCm/rocm-libraries/tree/develop/projects/miopen) can use the matrix for troubleshooting documentation. An unconditional gfx1201 solver defect is unsupported. For failures with clean defaults, capture [MIOpen command logging](https://rocm.docs.amd.com/projects/MIOpen/en/develop/reference/env_variables.html), the installed build and solver diagnostics. Redact machine-specific paths before sharing.
