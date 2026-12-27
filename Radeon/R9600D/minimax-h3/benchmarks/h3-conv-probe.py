"""Exercise two H3 encoder shapes on one ROCm GPU without model files."""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F


def sample(side):
    # Construct the causal zero prefix explicitly. No implicit Conv3d padding.
    x = torch.randn(1, 3, 1, side, side)
    w = torch.randn(128, 3, 3, 3, 3) * 0.1
    b = torch.randn(128) * 0.1
    padded = F.pad(x, (0, 0, 0, 0, 2, 0))
    ref = F.conv3d(padded, w, b).squeeze(2)
    tap = F.conv2d(x[:, :, 0], w[:, :, -1], b)
    torch.testing.assert_close(tap, ref, atol=2e-5, rtol=2e-5)
    return padded, w, b, ref


def evaluate(kind, x, w, b, ref, enabled, benchmark):
    try:
        with torch.backends.cudnn.flags(enabled=enabled, benchmark=benchmark,
                                        deterministic=False, allow_tf32=False):
            if kind == "conv3d":
                y = F.conv3d(x, w, b).squeeze(2)
            else:
                y = F.conv2d(x[:, :, -1].contiguous(), w[:, :, -1].contiguous(), b)
            torch.cuda.synchronize()
            y = y.cpu()
        delta = y - ref
        ok = torch.allclose(y, ref, atol=2e-5, rtol=2e-5)
        return dict(status="ok" if ok else "mismatch",
                    max_abs=float(delta.abs().max()),
                    relative_l2=float(delta.norm() / ref.norm()))
    except RuntimeError as exc:
        return dict(status="error", detail=str(exc).splitlines()[0][:200])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1101)
    if not args.cpu_only and not (torch.version.hip and torch.cuda.is_available()):
        parser.error("Select a ROCm GPU or use --cpu-only for the identity check")
    if not args.cpu_only:
        print(json.dumps(dict(torch=torch.__version__, hip=torch.version.hip,
                              gpu=torch.cuda.get_device_name(0),
                              gemm=os.getenv("MIOPEN_DEBUG_CONV_GEMM", "unset"),
                              direct=os.getenv("MIOPEN_DEBUG_CONV_DIRECT", "unset"),
                              find_mode=os.getenv("MIOPEN_FIND_MODE", "default"))))
    failures = 0
    for side in (130, 258):
        x, w, b, ref = sample(side)
        if args.cpu_only:
            print(json.dumps(dict(side=side, cpu_identity="ok")))
            continue
        x, w, b = (v.cuda() for v in (x, w, b))
        for kind, enabled, bench in (("conv3d", True, False),
                                     ("conv3d", True, True),
                                     ("conv3d", False, False),
                                     ("last_tap_2d", True, False)):
            result = evaluate(kind, x, w, b, ref, enabled, bench)
            print(json.dumps(dict(side=side, op=kind, enabled=enabled,
                                  benchmark=bench, **result)), flush=True)
            failures += result["status"] != "ok"
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
