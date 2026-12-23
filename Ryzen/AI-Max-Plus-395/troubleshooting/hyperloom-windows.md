# Hyperloom on Windows for Ryzen AI Max+ 395 and 495

Use this guide to check one integrated Radeon GPU and run a short, fixed-length
llama.cpp test. Start with HIP and one request. Increase concurrency only after
the previous session completes and releases its server.

| Processor, including PRO variants | Expected device | Evidence for the experimental Windows CLI |
| --- | --- | --- |
| Ryzen AI Max+ 395 | Radeon 8060S | Setup, GGUF checks and matching C1, C2 and C4 dry runs on a PRO 395 |
| Ryzen AI Max+ 495 | Radeon 8065S | Automated fixtures and replay of selected historical logs. A new hardware run is pending. |

The source CLI and the optional WorkBuddy/CodeBuddy adapter have separate
entry points and session directories. The original Hyperloom 1.3.0 PyPI
package alone cannot run this workflow. Its Linux setup and session commands
can fail on Windows while importing `grp` or accessing `os.O_DIRECTORY`.
Installing another Python package will not supply those operating-system features.

## Prepare a native Windows host

Use Windows x64, Python 3.12 x64 with the Python launcher, an AMD display
driver and a trusted Windows x64 build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases)
with its matching HIP or Vulkan DLLs. Keep the runtime together. This procedure
uses native processes and one GPU. It does not cover the NPU, Linux agent
workflows, kernel changes or a shared inference service.

For a comparable short test, use a local `gpt-oss-20b-MXFP4.gguf` file.
The 395 reference file was 12,109,565,632 bytes with SHA-256
`65d06d31a3977d553cb3af137b5c26b5f1e9297a6aaa29ae7caa98788cde53ab`.
A different hash identifies a different test input. Use absolute local paths
and substitute your own paths below.

## Check the source CLI without starting inference

The [tracking issue](https://github.com/AMD-AGI/Hyperloom/issues/3213)
covers the Windows port. The [first upstream pull request](https://github.com/AMD-AGI/Hyperloom/pull/3214)
addresses CLI discovery. The complete experimental command is available in
[the integration branch](https://github.com/hxhbluestar/Hyperloom/tree/17bb1d946b4bb0b24064447ed6584474d023ee5f).
Use Git for Windows and open PowerShell in a directory where you can create
a new checkout. The following commands keep Python dependencies local to it.

```powershell
$ErrorActionPreference = 'Stop'
git clone --branch submit/windows-native --single-branch https://github.com/hxhbluestar/Hyperloom.git Hyperloom-Windows-src
if ($LASTEXITCODE) { throw 'Clone failed' }
Set-Location -LiteralPath .\Hyperloom-Windows-src
git switch --detach 17bb1d946b4bb0b24064447ed6584474d023ee5f
if ($LASTEXITCODE) { throw 'Check the integration revision' }
py -3.12 -m venv .venv
if ($LASTEXITCODE) { throw 'Python 3.12 x64 required' }
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $python -m pip install 'PyYAML>=6.0' 'packaging>=23.0'
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
```

Keep the same shell open. The next commands use the checked-out source.
They set the Python search path for this process only.

```powershell
$ErrorActionPreference = 'Stop'
if (-not (Test-Path .\hyperloom\program\hyperloom\windows\cli.py)) { throw 'Windows runner missing' }
& $python -c "import sys; print(sys.version); assert sys.maxsize > 2**32"
if ($LASTEXITCODE) { throw 'Python 3.12 x64 required' }
$env:PYTHONPATH = 'hyperloom/program;hyperloom/libs;hyperloom/tools/bench-config-mgr'
$server = 'D:\llama.cpp\llama-server.exe'
$model = 'D:\models\gpt-oss-20b-MXFP4.gguf'
$backend = 'hip'
Get-FileHash -LiteralPath $model -Algorithm SHA256
& $python -m hyperloom windows --help
if ($LASTEXITCODE) { throw 'Check the source revision and Python search path' }
& $python -m hyperloom windows setup --server $server --backend $backend --json
if ($LASTEXITCODE) { throw 'Check the device and runtime libraries' }
```

Setup executes the supplied server with `--list-devices`. Check the processor
and device pair in the table. If needed, run `& $server --list-devices` directly.
A device listing can omit the GPU architecture. Record what it reports and
avoid architecture overrides. The commands pass the executable and backend
explicitly, so there is no need to save a machine-specific path.

For a sharded GGUF v2/v3 model, pass the first part, such as
`model-00001-of-00004.gguf`. Keep every part in the same local directory
without links. The first part can contain only metadata. Check each part's
checksum independently. File layout, size and modification time checks
cannot establish weight identity.

## Preview one case, then run it

Set `$c` to 1, 2 or 4. Repeat both blocks for each case, starting at 1.
Each session has a six-minute budget and one candidate setting. The input
has **128 tokens** and the target output has **16 tokens** per request.

```powershell
$c = 1
$deviceArgs = @('--server', $server, '--backend', $backend)
$shape = @('--conc', "$c", '--isl', '128', '--osl', '16')
$work = @('--model', $model, '--trials', '1', '--max-hours', '0.10') + $deviceArgs + $shape
& $python -m hyperloom windows check $model @deviceArgs @shape --trials 1 --max-hours 0.10 --json
if ($LASTEXITCODE) { throw 'Preflight failed' }
& $python -m hyperloom windows run @work --dry-run
if ($LASTEXITCODE) { throw 'Preview failed' }
```

Review the selected device, server arguments and memory headroom. The next
block loads the model and starts an owned loopback server. Run it only on
an idle GPU reserved for the test.

```powershell
& $python -m hyperloom windows run @work
if ($LASTEXITCODE) { throw 'Inspect the failed session before continuing' }
& $python -m hyperloom windows list --json
$id = Read-Host 'Session ID from the list'
& $python -m hyperloom windows inspect $id
```

To stop a live run, open a second shell in the same checkout, set
`$python` and `$env:PYTHONPATH` as above, list the sessions and set `$id` to the active
session ID. Run `& $python -m hyperloom windows cancel $id`. Allow up to
45 seconds for cleanup. Leave unrelated servers running.

### What counts as a pass

Read `~/.hyperloom/windows/sessions/<id>/MB-reports/MB-report.json`.
Check for `completed`, the expected device, full layer offload, GPU model
and KV buffers, effective parameters, completed requests and exact token
counts. Check synthetic output agreement with the baseline. Inspect failed
or skipped candidates separately. A null `chosen` retains the baseline.
A confirmed candidate applies only to this workload.

Record Windows and driver versions, CPU and GPU, RAM and BIOS allocation,
power mode, runtime build, backend, model checksums, KV precision and each
concurrency separately. Keep client time to first token and time per output
token separate from server prefill and decode rates. Report request rate
and aggregate output tokens per second over the full measured batch.
Session wall time also includes loading and verification. Use the batch timer for both rates.

### Memory and loading failures

Preflight requires more than 4 GiB of available host memory. Vulkan
also requires the weights to fit in the remaining host budget. Device memory
may include shared RAM. Never add it to free system RAM. During a run, the
runner stops its own job if free physical memory falls below the smaller of
3 GiB or one sixteenth of visible RAM, or commit headroom falls below 1 GiB.
A successful device probe or full layer count cannot guarantee a successful
load. CPU-mapped buffers may remain even with all layers on the GPU.

If a load fails, check matching runtime DLLs and the complete weights first.
Reduce concurrency or use a smaller GGUF before retrying. For Vulkan, use
a compatible server and repeat setup and preview with `$backend = 'vulkan'`.
This runner requires full layer offload.

## Optional local WorkBuddy and CodeBuddy connection

This section requires the separate **Hyperloom Windows 1.3.0+win.2** adapter.
Follow the [English adapter instructions](https://github.com/hxhbluestar/Hyperloom/tree/d7bf2b5a17c6a735b87235f8928654bf6c00525e/clients/windows-buddies) to prepare the separate directory and verify the pinned dependency. The client branch excludes the wheel. Verify its SHA-256 before use. The source CLI alone does not install
an MCP server. Open a **new** PowerShell window in the adapter directory
containing `start.py` and `Connect-Buddies.ps1`. Set the local paths again.

```powershell
$server = 'D:\llama.cpp\llama-server.exe'
$model = 'D:\models\gpt-oss-20b-MXFP4.gguf'
py -3.12 -m hyperloom setup --server $server --backend hip --save
if ($LASTEXITCODE) { throw 'Check the local adapter and device' }
.\Connect-Buddies.ps1 -Preview
```

Review the proposed changes. The installer registers a user-level
`hyperloom-windows` stdio MCP connection and skill, backing up existing
MCP configuration before changes. To select a single client, add
`-Client WorkBuddy` or `-Client CodeBuddy` to the preview and install
commands and pass the matching lowercase name to the verifier with `--client`.

```powershell
.\Connect-Buddies.ps1
py -3.12 -I -B -X utf8 .\verify_buddies.py --model $model
```

In WorkBuddy, enable the installed skill and confirm the local connector
after checking its Python executable and `start.py mcp` arguments. Look for
six enabled tools. In CodeBuddy Code CLI, run
`codebuddy mcp get hyperloom-windows` and check for `Connected`.
The verifier launches the configured stdio processes independently. Client
approval, a successful tool call and a GPU run are separate checks.

Try this in a fresh client session after substituting your model path.

> Use hyperloom_probe to check the local device. Use hyperloom_plan to preview
> D:\models\gpt-oss-20b-MXFP4.gguf with concurrency 1, 128 input tokens,
> 16 output tokens and a six-minute budget. Stop after the preview.

Keep the adapter in place while registered. To remove matching entries, run
`.\Connect-Buddies.ps1 -Uninstall` from the same directory with the same
client selection. Adapter reports live under its own `sessions` directory.
Keep local paths, raw logs, prompts and client configuration private.

## Historical checks and their limits

| Test setting | Value |
| --- | --- |
| 395 adapter smoke test, 2026-12-23 | Ryzen AI Max+ PRO 395, Radeon 8060S, Windows 11 build 26300, driver 32.0.32031.5009, llama.cpp b1215 HIP, adapter 1.3.0+win.1 |
| 395 workload | GPT-OSS-20B MXFP4, F16 KV, 128 synthetic input tokens and 16 output tokens. C1 completed 5/5 requests, C2 8/8 and C4 16/16 across baseline and candidate rounds. Each session retained its baseline. |
| 395 client checks | WorkBuddy 5.13.2 and CodeBuddy Code CLI 2.191.6 connected with win.1. Separate win.2 stdio checks enumerated six tools and read an existing report. No new client-driven GPU run was established. |
| 495 prototype | Ryzen AI Max+ 495, Radeon 8065S, Windows 11 29728.1002, driver 32.0.32031.5009, Python 3.12.10, llama.cpp b13642 (b580dc116). BIOS reserved 128 GB, leaving about 63.68 GiB visible to the OS. |
| 495 workload | Qwen3.8-Flash-Next UD-Q4_K_XL, four shards totaling 111,334,654,778 bytes, C1 with 4,096 context tokens per slot. HIP completed 8/8 requests with 49/49 layers and 16 output tokens. Vulkan completed 18/18 with 8/49 layers, mmap, lazy loading, a 28,672 MiB process working-set cap and 8 output tokens. |

The 495 Vulkan full-offload attempt failed despite 170,884 MiB reported free.
The successful hybrid configuration is outside the source runner. Different
offload and output lengths preclude a HIP versus Vulkan speed comparison.
These checks establish neither long-context behavior nor sustained stability
or application accuracy. Repeat the source CLI test on each target before
reporting hardware compatibility or performance.
