# 在 AMD 锐龙 AI Max+ 395 / 495 上运行 Unlimited-OCR 2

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
