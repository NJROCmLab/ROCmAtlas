# 在 AMD 锐龙 AI Max+ 395 / 495 上运行 Unlimited-OCR 2

[Ubuntu 24.04](#ubuntu-2404) · [Windows 11](#windows-11)

## Ubuntu 24.04

[下载 Linux 运行包和源码](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-ubuntu-hip-v1.0.0/Unlimited-OCR2-gfx1151-Ubuntu-24.04-x86_64-HIP-v1.0.0.tar.gz) · [英文部署指南](ubuntu-hip.md) · [校验文件](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-ubuntu-hip-v1.0.0/SHA256SUMS.txt) · [实测 CSV](ubuntu-hip-results.csv)

请使用 **Ubuntu 24.04 x86-64**。这个版本使用 Linux 的 HIP 引擎，运行包自带可执行程序、共享库、源码补丁和启动脚本。与 Windows 版共用原始 GGUF 权重，PDF 渲染组件要用 Linux 版。

本次实测环境为锐龙 AI Max+ PRO 395、Radeon 8060S、ROCm 7.2.0 和 **WSL2 中的 Ubuntu 24.04.5**。原生 Ubuntu 和 495 还需要分别做实机验证。原生 Ubuntu 请先确认 AMD 驱动正常，当前账号能访问 `/dev/kfd` 和 `/dev/dri` 下的渲染设备。WSL2 请检查 `/dev/dxg` 和 Windows 显卡驱动。

### 安装与检测

在 Ubuntu 终端里补齐基础依赖。建议在 Linux 主目录预留 10 GiB 空间，使用可选的本地 ROCm 运行库再多留 6 GiB，长文档还要考虑临时文件。

```bash
sudo apt-get update
sudo apt-get install python3 python3-venv ca-certificates curl libnuma1 libgomp1 libdrm-amdgpu1 libelf1t64
```

把上方的压缩包下载到本机，切换到下载目录，校验后解压到新的 Linux 目录。WSL2 建议使用 `$HOME` 下的目录，保留可执行权限和符号链接。

```bash
set -e
archive=Unlimited-OCR2-gfx1151-Ubuntu-24.04-x86_64-HIP-v1.0.0.tar.gz
echo "fbd47bde802c36144ce036a36a8de03186b59cd3da3518e42d20292bb83644a5  $archive" | sha256sum -c -
mkdir "$HOME/ocr-ubuntu-v1"
tar -xzf "$archive" -C "$HOME/ocr-ubuntu-v1"
cd "$HOME/ocr-ubuntu-v1/Unlimited-OCR2-gfx1151"
sha256sum -c --quiet MANIFEST.sha256
```

已有 ROCm 7.2 环境可直接使用，非默认路径先设置 `ROCM_PATH`。没有配好 HIP 运行库时，可在解压目录运行 `./rocm-local.sh`，它会下载并校验约 2.7 GB 的 AMD 软件包，提取到当前目录的 `.rocm-local/`，无需替换系统驱动。若存在本地运行库，程序会优先使用它。

阅读 `NOTICE.md` 后执行以下命令。首次安装会另行下载约 3 GB 的模型和 PyMuPDF，按固定哈希校验并在本地重排权重。

```bash
./setup.sh
./verify.sh
./check.sh
./ocr.sh samples/smoke.pdf --out "$HOME/ocr-smoke" --workers 4 --queues 4 --record-hashes
cat "$HOME/ocr-smoke/ocr.txt"
```

看到 `gfx1151` 和 `ROCm0` 后，检查三页结果中是否依次出现 120、240、360。离线机器可以在另一台电脑按[英文离线安装清单](ubuntu-hip.md#offline-setup)准备文件，使用 `./setup.sh --offline /path/to/files`。需要本地 ROCm 运行库时也支持 `./rocm-local.sh --offline /path/to/debs`。

### 识别实际文件

WSL2 用户请把运行目录、模型和任务输出都放在 Linux 文件系统内。程序在任务前后会读取模型文件做校验。单独复测时，把模型放在挂载的 Windows 磁盘上会明显增加等待时间。

将 PDF 路径换成自己的文件，输出目录应当尚未创建。建议先用四路。

```bash
./ocr.sh "$HOME/docs/input.pdf" --out "$HOME/ocr-job-01" --workers 4 --queues 4 --batch-pages 128 --record-hashes
```

任务中断后保留输出目录，在相同命令后追加 `--resume`。测试八路时改为 `--workers 8` 并使用新目录。打开 `result.json` 检查 `complete` 和页码，合并结果保存在 `ocr.txt`。

### 实测与验收

| 输入 | 并行路数 | 总耗时 | 平均秒/页 |
| --- | ---: | ---: | ---: |
| 14 页文章 | 4 | 46.081 秒 | 3.291 |
| 14 页文章 | 8 | 48.724 秒 | 3.480 |

两档各跑一次，Linux 版输出逐字节相同。与 Windows 版对比时，部分坐标及文字有差异。请根据原件抽查金额、编号、表格和段落末尾。当前这组文章建议优先用四路。

另用 3 页短样例重复 70 次，分两批识别 210 页，页码顺序和每页的库存数量全部通过。可用下面的命令在目标机复测。

```bash
.venv/bin/python3 -IB samples/check_long.py "$HOME/ocr-test-210" --workers 4
```

Linux 版从系统接口读取整张显卡的 VRAM 和 GTT，并单独记录子进程常驻内存。此次 WSL2 环境没有提供显存计数器，相应字段留空。Linux 版没有显存硬上限，切换并行档位也不会触发 Windows 版的显存停止线。

## Windows 11

[英文部署指南](windows-hip.md) · [下载 Windows 运行包](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-hip-v1.0.0/Unlimited-OCR2-gfx1151-Windows-x64-HIP-v1.0.0.zip) · [校验文件](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-hip-v1.0.0/SHA256SUMS.txt) · [原生源码补丁和构建脚本](https://github.com/NJROCmLab/ROCmAtlas/releases/download/ryzen-unlimited-ocr2-hip-v1.0.0/Unlimited-OCR2-gfx1151-native-source-v1.0.0.zip) · [实测 CSV](windows-hip-results.csv)

这套工具用 AMD 集成显卡在本机识别 PDF。每页单独保存，最后按原页码合并成带版面标记的文本。第一次用，建议从**四路并行**开始。显卡还有余量、要处理长文档时，再试八路。

**实测机器是锐龙 AI Max+ PRO 395，配备 Radeon 8060S 集成显卡和 128 GB 共享内存。** 如果你使用 495，请先确认显卡目标为 gfx1151，跑通下面的三页样例，再用自己的文件测速。这里还没有 495 的实测成绩。

## 1. 下载和安装

准备 Windows 11 64 位系统、兼容的 AMD 显卡驱动和约 10 GiB 的可用磁盘空间。长文档还要给临时图片和输出留出空间。运行包自带 Python、HIP 推理引擎和所需运行库。

下载上方的 **Windows 运行包**，在下载目录打开 PowerShell。使用新的、可写的短英文目录。下面第一步会核对压缩包，校验失败时请停止。

```powershell
$zip = Join-Path (Get-Location) 'Unlimited-OCR2-gfx1151-Windows-x64-HIP-v1.0.0.zip'
$expected = '276b13437afb7098d8828be681a6905367af6daf7f07574c0e688b494f3ef84b'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP checksum mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath C:\OCR -ErrorAction Stop
Set-Location -LiteralPath C:\OCR\Unlimited-OCR2-gfx1151
```

阅读包内的 `NOTICE.md`，了解模型和 PyMuPDF 等组件的许可条件。首次安装会从 Hugging Face 和 PyPI 获取约 3 GB 的模型、视觉投影文件及 PDF 渲染组件。安装脚本校验下载内容，在本地重排模型权重，保留量化数值。安装完成后可以离线处理 PDF。

```powershell
.\setup.cmd
if ($LASTEXITCODE) { throw 'Setup failed' }
.\verify.cmd
if ($LASTEXITCODE) { throw 'Verification failed' }
.\check.cmd
```

看到类似 `ROCm0: AMD Radeon(TM) 8060S Graphics` 的设备信息，再继续下一步。如果没有显示目标显卡，请先检查驱动。多显卡机器还要核对运行日志中的实际加载设备。

**离线安装**可在联网机器上下载以下三个文件，保留原文件名，和运行包一起拷到目标电脑。

- [Unlimited-OCR-2-Q4_K_M.gguf](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/resolve/1e3e5f3e82435578cd1e3c191673e1444b617f52/Unlimited-OCR-2-Q4_K_M.gguf)
- [mmproj-Unlimited-OCR-2-F16.gguf](https://huggingface.co/RX5950XT/Unlimited-OCR-2-GGUF/resolve/1e3e5f3e82435578cd1e3c191673e1444b617f52/mmproj-Unlimited-OCR-2-F16.gguf)
- [pymupdf-1.27.2.3-cp310-abi3-win_amd64.whl](https://files.pythonhosted.org/packages/44/47/5fb10fe73f96b31253a41647c362ea9e0380920bddf16028414a051247fc/pymupdf-1.27.2.3-cp310-abi3-win_amd64.whl)

假设三个文件放在 `D:\offline`，把上面的 `.\setup.cmd` 换成 `.\setup.cmd --offline D:\offline`，然后依次执行 `.\verify.cmd` 和 `.\check.cmd`。

## 2. 用三页样例确认功能

```powershell
.\ocr.cmd .\samples\smoke.pdf --out .\smoke-result --workers 4 --gpu-budget-gib 6 --record-hashes
if ($LASTEXITCODE) { throw 'OCR failed' }
$r = Get-Content -LiteralPath .\smoke-result\result.json -Raw -Encoding UTF8 | ConvertFrom-Json
if (!$r.complete -or ($r.completed_pages -join ',') -ne '1,2,3') { throw 'Incomplete result' }
Get-Content -LiteralPath .\smoke-result\ocr.txt -Encoding UTF8
```

检查三页中依次出现的 **120、240、360**，同时核对页序。`<PAGE>`、`<BLOCK>`、`<FORK>` 是保留下来的版面标记。短样例包含启动开销，适合检查安装和识别功能。

## 3. 换成自己的文件

将输入文件和输出目录换成自己的路径。每个新任务使用一个尚未创建的输出目录。与其他应用共用机器时，优先试四路。

```powershell
.\ocr.cmd D:\docs\input.pdf --out D:\ocr-results\job04 --workers 4 --queues 4 --gpu-budget-gib 6 --batch-pages 128 --record-hashes
```

要试八路，换一个新目录。默认识别整份 PDF。指定 `--first-page 1 --pages 14` 可以只测前 14 页，前提是文件至少有 14 页。

```powershell
.\ocr.cmd D:\docs\input.pdf --out D:\ocr-results\job01 --workers 8 --queues 4 --gpu-budget-gib 8 --batch-pages 128 --record-hashes
```

每批最多 128 页，更长的 PDF 自动分批。每个工作线程独立处理一页，多个线程共用一份模型和视觉编码器。跨页表格、跨页段落仍需按原稿核对。

任务中断后保留整个输出目录，在原命令末尾追加 `--resume`。下面对应刚才的八路任务。

```powershell
.\ocr.cmd D:\docs\input.pdf --out D:\ocr-results\job01 --workers 8 --queues 4 --gpu-budget-gib 8 --batch-pages 128 --record-hashes --resume
```

程序会核对输入文件、模型、引擎、设备、驱动、参数及已保存页面的校验值。更改驱动或切换并行档位后，请用新目录重新测试。批次中缺少的页面会尝试单页重试，第二次重试把上下文和输出上限分别扩大到 4,096 和 3,000 个 token。如果触发显存保护，请先检查可用资源。

## 4. 怎么读成绩

| 并行路数 | 目标预算 GiB | 采样停止线 GiB | 总耗时（秒） | 平均秒/页 | GPU 提交内存峰值 GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 6 | 5.70 | 534.734 | 2.546 | 5.546 |
| 8 | 8 | 7.60 | 502.563 | 2.393 | 6.434 |

两档分别在 2026 年 12 月 1 日和 2 日各跑了一次，输入为同样的 **14 页重复 15 次，共 210 页**，分成 128 页和 82 页两批。计时含输入校验、页面渲染、两次模型加载、识别、保存进度和合并文本。不同文档的字数、表格和版面复杂度都会影响速度。

内存数值来自 Windows 对 OCR 子进程的 GPU 提交内存采样，约每 100 毫秒取一次值。6 GiB 和 8 GiB 是运行目标，瞬时值可能超过停止线。若要同时运行其他大模型，需另测整机占用和双方速度。

## 5. 验收结果

- 打开 `result.json`，核对 `complete` 为 `true`，`completed_pages` 与请求的页码完全一致。完整新任务用 `seconds_per_page` 看平均速度，续跑任务该字段为空。
- 打开 `ocr.txt` 看合并文本，`pages` 目录可以定位单页。重点抽查首页、中间页、末页、第 128 与 129 页，以及空白页、密集表格和小字页。
- 两档实测合并文件的 SHA-256 一致。识别准确率仍要以人工核对的原稿为准，尤其检查金额、证件号码、日期、表格错列和末行截断。
- `*.memory.csv` 记录内存变化，`*.log` 可查显卡加载、输出长度和页面结束状态。处理敏感材料时，输出、日志和检查点都应留在受控环境。

[返回锐龙 AI Max+ 395 目录](../README.md)
