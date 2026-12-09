# R9600D G16: MES pipe 1 TLB invalidation and a false workload stop

During 16-GPU MiniMax-H3 testing, two events looked like the same MES failure in the job log. AMDGPU could report a TLB invalidation timeout after reading a zero completion word. After the driver gained a bounded reread, the G16 health check could still abort on the driver's message reporting a **successful** reread. With both changes in place, a G16 replay logged three delayed completions and finished all four video requests. [Validation results](mes-pipe1-tlb-completion-results.csv) · [MiniMax-H3 workload guide](../../minimax-h3/lightx2v.md)

## Recognize the two signatures

On December 4, 2026 at 05:28:25.349365 UTC, the original driver logged the following message. At 05:28:25.352002 UTC it entered the MMIO fallback. The log contains a single sample of the original command's completion word.

```text
MES(1) failed to respond to msg=INVALIDATE_TLBS fence_wait_ret=2099962 status=0x0_0
```

On December 5 at 13:06:28.962361 UTC, the patched driver logged the following message. The G16 monitor matched the phrase `MES INV_TLBS pre-recovery` and stopped the job even though the completion word had reached 1.

```text
amdgpu 0000:8a:00.0: MES INV_TLBS pre-recovery pipe=1 seq=2845617 wb=560 pasid=8106 fw_hub=0 fence_wait_ret=2099864 first=0x0000000000000000 last=0x0000000000000001 polls=1
```

The query fence and the original invalidation have separate writebacks. A positive `fence_wait_ret` means the query fence completed. In the second record, the driver still owned the original writeback slot when it read that slot first as 0 and then as 1. This establishes when the CPU observed success. It leaves open when firmware wrote the word, why visibility was delayed, and whether any particular historical timeout would have completed on a reread.

## Driver change and build baseline

The scoped change runs for AMD PCI `1002:7551`, subsystem `1002:0e11`, on the KIQ pipe (pipe 1) for `INVALIDATE_TLBS`. If the query fence has completed and the first read is zero, the driver retains the slot and samples it up to 50 more times using `dma_rmb()` and `READ_ONCE()`. Each poll requests a 1 µs delay. Only the exact 64-bit value 1 completes the request. A fence timeout, persistent zero or unexpected status still enters the error path. [Tested driver patch](0001-amdgpu-mes12-observe-kiq-invalidate-status.patch)

| Tested component | Value |
| --- | --- |
| GPU / workload | 16 × Radeon AI PRO R9600D, MiniMax-H3 G16 |
| Kernel / AMDGPU DKMS / MES-KIQ firmware | `6.17.0-42-generic` / `7.2.3.31700000` / `0x97` |
| Loaded patched AMDGPU srcversion | `8BE15402737564785C63653` |
| Patch SHA-256 | `0a72d3dac12fcc79a91d26a0f3c4b79af27fb8e6d51c513dba573f1bf3620cbc` |

Set `case_dir` to the absolute path containing this guide. In a clean, independent copy of the matching driver tree containing `amd/amdgpu/`, verify the input and apply the patch.

```bash
set -eu
patch_file="$case_dir/0001-amdgpu-mes12-observe-kiq-invalidate-status.patch"
printf '%s  %s\n' d8499e6faa79662cd57868f66889eadb83a56a04e9b1c1664635b5ff2caaa676 \
    amd/amdgpu/mes_v12_0.c | sha256sum -c -
git apply --check "$patch_file"
git apply "$patch_file"
```

Rebuild with the vendor's DKMS configuration, target kernel headers and matching toolchain. In the configured patched build tree, `python3 "$case_dir/test_pipe1.py" "$PWD"` compiles the complete driver source file with the saved Kbuild compiler command, then exercises its submission and completion functions against real headers. The tree needs its generated headers and `amd/amdgpu/.mes_v12_0.o.cmd`. The reference run used GCC 13 and passed 18 cases, including first- and last-poll success, persistent zero and fence timeout. [Test runner](test_pipe1.py) · [CPU cases](test_pipe1.c)

Drain GPU jobs for deployment. Save the current source package, module and boot image. Install the locally built module using the site's signing and DKMS procedures, regenerate the target initramfs and verify its module copy before rebooting. After boot, compare `uname -r` and `cat /sys/module/amdgpu/srcversion` with the intended kernel and local build. Carry the patch in the maintained DKMS package for subsequent rebuilds. To roll back, restore the previous package and module, restore or rebuild the corresponding initramfs, reboot and verify the original srcversion. A different kernel requires a new build. A different source baseline, device or subsystem requires a driver maintainer to check the completion protocol and scope before porting.

## Correct the workload health check

The [standalone journal checker](mes_check.py) provides a model-independent entry point for an existing scheduler. Keep it beside [mes_kernel_health.py](mes_kernel_health.py). On each participating Linux host, run the first two commands before launching the job. Run the final command on each health poll and once after job cleanup. An account with direct system journal access can use the commands as shown. If the site grants access through noninteractive sudo, add `--sudo` to both invocations to elevate just `journalctl`.

```bash
run_dir=$(mktemp -d)
python3 "$case_dir/mes_check.py" begin "$run_dir"
# Launch the existing workload only after begin returns 0.
python3 "$case_dir/mes_check.py" check "$run_dir"
```

Exit 0 from `begin` confirms that a checkpoint was saved. Exit 0 from `check` confirms that the available window was scanned and no stop condition was detected. Exit 1 reports a detected fault and saves `HARDWARE_STOP.json`. Exit 2 signals incomplete evidence, including insufficient permission, reboot or a missing checkpoint. A host-wide window can include events from other jobs. Use the allocated devices and workload records to establish attribution.

Use the complete kernel log window for each job and a separate writable evidence directory. The Linux classifier below records successful retries once in `mes-retries.log` and returns the raw fault lines. Give it the full window on each health poll and check again after cleanup. Route faults to the scheduler's existing stop handler. A successful retry and a GPU reset can occur in the same window. [Reference classifier](mes_kernel_health.py)

```python
from mes_kernel_health import hardware_faults

faults = hardware_faults(kernel_log_text, run_dir)  # run_dir is an existing pathlib.Path
if faults:
    raise RuntimeError("\n".join(faults))
```

For a manual check on Linux, record `start=$(date -u --iso-8601=seconds)` and `boot_id=$(cat /proc/sys/kernel/random/boot_id)` before starting the workload. After cleanup, capture the same boot's system kernel journal using an account with access, then inspect the records together.

```bash
sudo journalctl -k --boot="$boot_id" --utc --since "$start" --no-pager -o short-iso-precise > kernel-window.log
grep -Ei -C 2 'MES INV_TLBS pre-recovery|MES.*(failed|timeout|timed out)|GPU (reset|recovery)|ring .*timeout' kernel-window.log
```

| Observation | Operator action |
| --- | --- |
| Pipe 1, positive query fence, exact `first=0`, `last=1`, `polls=1…50` | Record the retry and let the job continue if no fault accompanies it. Match the PCI address and request sequence across logs. |
| Persistent zero, error completion, MES timeout or GPU reset | Stop further replays and retain the full journal window and workload status. |
| Reboot, unreadable journal or missing history | Mark coverage incomplete. A blank unprivileged query can hide system entries. |

## G16 replay results

On December 5, 2026, the final G16 replay ran one warmup and three measured requests. All four returned HTTP 200 and passed audio/video decode checks with 124 frames each. The CSV durations are client elapsed times from this replay. A performance comparison would require matched runs on both driver versions. All three delayed completions reached 1 on the first reread, the workload exited 0, and no unresolved retry, MES timeout or GPU reset appeared through cleanup. A separate replay campaign captured five delayed completions. These are distinct observations. The driver predicate does not depend on a model name. Qwen and GLM workloads still need their own replay and output checks.
