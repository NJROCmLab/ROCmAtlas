#!/usr/bin/env bash
# GLM-5.2-FP8（glm_moe_dsa / DeepSeekMTPModel）ATOM 部署脚本 —— 256K 上下文
# 目标主机：172.25.12.5（node3）；容器 atom_glm52_256k；服务端口 8000。
#
# 运行方式：常驻容器 + 容器内启动
#   - 镜像 glm52-atom:mi308x-patched-20260828，ATOM 树 /app/ATOM
#   - TP8 占满 8 张 MI308X，fp8 KV cache
#   - max_num_seqs=512，gpu-memory-utilization=0.83，关闭 prefix caching，MTP-3
#   - 不传 --max-model-len（由模型 config 解析为 1048576）
#   - ptpc_fp8 在线量化，exclude lm_head / embed_tokens / mlp.gate
#
# 这套配置就是产生 benchmark_summary_glm52_atom_0828.csv（最优基线）的配置。
#
# 前置：宿主机 PTL 必须为 Enabled / VECTOR,F8（脚本会检查并提示修复命令）。
#   未启用时满载 GFX 时钟只有约 1.4 GHz，启用后约 1.8 GHz。
#
# 用法：deploy_glm52_256k.sh [start|--dry-run|--check|--observe]   （默认 start）
#   start     预检 -> 建/复用容器 -> 容器内启动服务 -> 等待就绪 -> 打印调用示例
#   --dry-run 只打印将要执行的命令，不做任何改动
#   --check   只做就绪检查并打印调用示例
#   --observe 不启动服务，仅监视已存在的服务
set -euo pipefail
exec python3 -u - "$@" <<'PY'
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.request

IMAGE = 'glm52-atom:mi308x-patched-20260828'
CONTAINER = 'atom_glm52_256k'
SERVED = 'GLM-5.2-FP8'
PEER_CONTAINER = 'atom_glm52'
PEER_SERVED = 'GLM-5.2-FP8'
PEER_PIDFILE = '/data/results/atom_glm52_server.pid'
MODEL_DIR = os.environ.get('MODEL_DIR', '/volumes/oss2/models')
RESULT_DIR = os.environ.get('RESULT_DIR', '/volumes/oss2/glm5-atom-results')
MODEL = '/data/models/GLM-5.2-FP8'
ATOM_ROOT = '/app/ATOM'
INNER_SCRIPT = '/opt/start_glm52_256k.sh'
LOG = '/data/results/atom_glm52_256k_server.log'
PIDFILE = '/data/results/atom_glm52_256k_server.pid'
PORT = int(os.environ.get('PORT', '8000'))
TP = 8
GPU_COUNT = 8
# 本版不传 --max-model-len，让 ATOM 从模型 config 的 max_position_embeddings 解析；
# 日志里 Engine kwargs 显示 'max_model_len': None，解析后的值见
# "Concurrent capacity vs context length (max_model_len=1048576, ...)" 行。
MAX_MODEL_LEN = 1048576
PASS_MAX_MODEL_LEN = False
TIMEOUT = int(os.environ.get('STARTUP_TIMEOUT', '7200'))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'start'
if MODE == 'start':
    MODE = '--start'
assert MODE in ('--dry-run', '--check', '--start', '--observe') and len(sys.argv) <= 2, \
    'Usage: deploy_glm52_256k.sh [start|--dry-run|--check|--observe]  (default: start)'
assert 1 <= PORT <= 65535 and 600 <= TIMEOUT <= 21600, 'PORT range 1..65535; STARTUP_TIMEOUT range 600..21600'

ONLINE_QUANT = ('{"global_quant_config":"ptpc_fp8",'
                '"exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}')

SERVER = [
    '/opt/venv/bin/python', '-u', '-m', 'atom.entrypoints.openai_server',
    '--model', MODEL,
    '--served-model-name', SERVED,
    '--host', '0.0.0.0', '--server-port', str(PORT), '--trust-remote-code',
    '--tensor-parallel-size', str(TP),
    '--kv_cache_dtype', 'fp8', '--block-size', '16',
    '--max-num-seqs', '512',
    '--gpu-memory-utilization', '0.83',
    '--cudagraph-capture-sizes', '[1,2,4,8,16,32,64]',
    '--no-enable_prefix_caching',
    '--online_quant_config', ONLINE_QUANT,
    '--num-speculative-tokens', '3',
    '--method', 'mtp',
]
if PASS_MAX_MODEL_LEN:
    SERVER += ['--max-model-len', str(MAX_MODEL_LEN)]

# 服务存活判定：PID 存在、非僵尸（kill -0 对 <defunct> 也会成功）、且命令行确实是
# 本服务（容器重建后 PID 会被复用，只比 PID 会误判）。
ALIVE_BODY = [
    'local p s c',
    'p=$(cat "$PIDF" 2>/dev/null || true)',
    '[ -n "$p" ] || return 1',
    'kill -0 "$p" 2>/dev/null || return 1',
    's=$(awk \'{print $3}\' "/proc/$p/stat" 2>/dev/null || true)',
    '[ "$s" != Z ] || return 1',
    'c=$(tr \'\\0\' \' \' < "/proc/$p/cmdline" 2>/dev/null || true)',
    'case "$c" in *atom.entrypoints.openai_server*) return 0;; *) return 1;; esac',
]
ALIVE_FUNC = ['alive() {'] + ['  ' + x for x in ALIVE_BODY] + ['}']
# 单行版本供 docker exec bash -c 使用：函数体必须用 '; ' 拼接，用空格会拼成一条命令。
ALIVE_SNIPPET = ('PIDF=' + PIDFILE + '; alive() { ' + '; '.join(ALIVE_BODY)
                 + '; }; alive && echo yes')
INNER = '\n'.join([
    '#!/bin/bash',
    'set -euo pipefail',
    'cd ' + ATOM_ROOT,
    'export PYTHONPATH=' + ATOM_ROOT,
    'LOG=' + LOG,
    'PIDF=' + PIDFILE,
] + ALIVE_FUNC + [
    'if alive; then',
    '  echo "服务已在运行 pid=$(cat "$PIDF")" >&2',
    '  exit 3',
    'fi',
    'nohup ' + ' '.join(shlex.quote(x) for x in SERVER) + ' > "$LOG" 2>&1 < /dev/null &',
    'echo $! > "$PIDF"',
    'echo "PID=$! LOG=$LOG"',
]) + '\n'

RUN = [
    'docker', 'run', '-d', '--name', CONTAINER,
    '--ipc=host', '--network=host', '--privileged',
    '--device=/dev/kfd', '--device=/dev/dri',
    '--group-add', 'video',
    '--cap-add=CAP_SYS_ADMIN', '--cap-add=SYS_PTRACE',
    '--security-opt', 'seccomp=unconfined', '--security-opt', 'apparmor=unconfined',
    '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864', '--ulimit', 'nofile=65536:524288',
    '--shm-size=128G',
    '-e', 'HOME=/data/results/atom-home-node3',
    '-e', 'HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7',
    '-e', 'GPU_ARCHS=gfx942',
    '-e', 'ATOM_PROFILER_MORE=0',
    # 必须：跳过 aiter 调优表，避免选了本镜像未编译的 kernel 导致 EngineCore 初始化崩溃。
    '-e', 'AITER_BYPASS_TUNE_CONFIG=1',
    '-e', 'AITER_LOG_LEVEL=WARNING',
    '-e', 'AITER_QUICK_REDUCE_QUANTIZATION=INT4',
    '-e', 'AITER_USE_FLYDSL_MOE_SORTING=1',
    '-v', MODEL_DIR + ':/data/models:ro',
    '-v', RESULT_DIR + ':/data/results',
    '-w', ATOM_ROOT,
    IMAGE, 'sleep', 'infinity',
]

KEY_LOG = re.compile(
    r'error|exception|traceback|fail|warning|load|weight|shard|compil|graph|warm|cache|memory|kv|'
    r'ready|startup|uvicorn|running on|dspark|mtp|speculat|quant|rank.*init', re.I)


def say(message):
    print(message, flush=True)


def docker_out(*args, check=True):
    result = subprocess.run(['docker', *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise SystemExit('docker ' + ' '.join(args) + ' 失败：' + (result.stderr or result.stdout).strip())
    return result.stdout


def docker_json(*args):
    return json.loads(docker_out(*args))


def request_json(path, timeout=5):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://127.0.0.1:%d%s' % (PORT, path), timeout=timeout) as response:
        return json.load(response)


def healthy():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://127.0.0.1:%d/health' % PORT, timeout=5) as response:
        return response.status == 200


def log_field(pattern):
    """在容器内 grep 服务日志，返回最后一个匹配。pattern 是 ERE，必须不含单引号。"""
    result = subprocess.run(
        ['docker', 'exec', CONTAINER, 'bash', '-c',
         "grep -aoE '%s' %s | tail -n 1" % (pattern, LOG)],
        capture_output=True, text=True)
    return (result.stdout or '').strip()


def verify_effective_config():
    """核对实际生效的引擎参数。

    ATOM 的 /v1/models 只返回 id/object/created/owned_by，不带这些字段，所以从日志取：
      - "Engine kwargs: {... 'enable_prefix_caching': False ... 'max_model_len': None ...}"
        是**请求值**（本版不传 --max-model-len，故为 None）
      - "Concurrent capacity vs context length (max_model_len=1048576, ..., pool_blocks=N)"
        是**解析后**的上下文长度与 KV 池大小
    """
    checks = []
    resolved = log_field(r'max_model_len=[0-9]+')
    match = re.search(r'=(\d+)', resolved)
    if match is None:
        say('[校验] 日志中未找到解析后的 max_model_len，跳过该项校验。')
    elif int(match.group(1)) != MAX_MODEL_LEN:
        raise SystemExit('实际生效 max_model_len=%s，期望 %d，拒绝继续。' % (match.group(1), MAX_MODEL_LEN))
    else:
        checks.append('max_model_len=%d' % MAX_MODEL_LEN)

    prefix_cache = log_field(r'enable_prefix_caching.: (True|False)')
    if prefix_cache.endswith('False'):
        checks.append('prefix caching 已关闭')
    elif prefix_cache:
        raise SystemExit('实际 %s，期望关闭（--no-enable_prefix_caching 未生效），拒绝继续。' % prefix_cache)

    pool = log_field(r'pool_blocks=[0-9]+')
    if pool:
        checks.append('KV %s' % pool)

    if checks:
        say('[校验] ' + '；'.join(checks) + '。')


def ready_once():
    if not healthy():
        raise RuntimeError('health 未通过')
    records = request_json('/v1/models').get('data', [])
    names = [x.get('id') for x in records]
    if SERVED not in names:
        raise RuntimeError('模型 %s 尚未注册（端口 %d 当前提供的模型：%s）'
                           % (SERVED, PORT, names or '无'))


def print_usage():
    host = os.environ.get('API_HOST', '172.25.12.5')
    body = {
        'model': SERVED,
        'messages': [{
            'role': 'user',
            'content': '现在你的身份是刘备，而我是关羽，请在这个背景下完成对话。大哥，我等何日光复大汉',
        }],
        'temperature': 0.6, 'top_p': 0.95, 'top_k': 20,
        'max_tokens': 2048, 'stream': False,
    }
    say('')
    say('[就绪] 健康检查通过，模型名称与上下文长度已确认。')
    say('模型：%s（TP%d，max_model_len=%d）' % (SERVED, TP, MAX_MODEL_LEN))
    say('OpenAI API：http://%s:%d/v1' % (host, PORT))
    say('本机 API：http://127.0.0.1:%d/v1' % PORT)
    say('日志：docker exec %s tail -f %s' % (CONTAINER, LOG))
    say('停止：docker exec %s bash -c \'kill "$(cat %s)"\'' % (CONTAINER, PIDFILE))
    say('调用示例：')
    say('curl --fail http://127.0.0.1:%d/v1/chat/completions \\\n  -H \'Content-Type: application/json\' \\\n  -d %s'
        % (PORT, shlex.quote(json.dumps(body, ensure_ascii=False))))
    say('性能测试（容器内）：')
    say('python -m atom.benchmarks.benchmark_serving --backend vllm \\\n'
        '  --model %s --tokenizer %s --base-url http://127.0.0.1:%d \\\n'
        '  --dataset-name random --random-input-len 1024 --random-output-len 1024 \\\n'
        '  --random-range-ratio 1.0 --num-prompts 10 --max-concurrency 1 \\\n'
        '  --request-rate inf --ignore-eos --save-result --save-detailed \\\n'
        '  --percentile-metrics ttft,tpot,itl,e2el --result-dir /data/results/benchmark_isl1024_osl1024_c1'
        % (SERVED, MODEL, PORT))


def port_free():
    with socket.socket() as sock:
        try:
            sock.bind(('0.0.0.0', PORT))
        except OSError:
            return False
    return True


def inner_pid(container=CONTAINER):
    result = subprocess.run(
        ['docker', 'exec', container, 'bash', '-c', 'cat %s 2>/dev/null' % PIDFILE],
        capture_output=True, text=True)
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    return int(text) if text.isdigit() else None


def inner_alive(container=CONTAINER):
    result = subprocess.run(
        ['docker', 'exec', container, 'bash', '-c', ALIVE_SNIPPET],
        capture_output=True, text=True)
    return result.stdout.strip() == 'yes'


def peer_running():
    found = subprocess.run(['docker', 'container', 'inspect', PEER_CONTAINER], capture_output=True, text=True)
    if found.returncode != 0:
        return False
    state = json.loads(found.stdout)[0]['State']
    return bool(state.get('Running')) and inner_alive(PEER_CONTAINER)


def check_ptl():
    out = subprocess.run(['amd-smi', 'static', '--limit', '--json'], capture_output=True, text=True)
    if out.returncode != 0:
        say('[预检] amd-smi 不可用，跳过 PTL 检查。')
        return
    data = json.loads(out.stdout).get('gpu_data', [])
    if len(data) != GPU_COUNT:
        raise SystemExit('检测到 %d 张 GPU，期望 %d 张' % (len(data), GPU_COUNT))
    bad = [(g.get('gpu'), g['limit'].get('ptl_state'), g['limit'].get('ptl_format'))
           for g in data
           if str(g['limit'].get('ptl_state')).lower() != 'enabled'
           or str(g['limit'].get('ptl_format')).upper() != 'VECTOR,F8']
    if bad:
        raise SystemExit('PTL 未就绪（需 Enabled / VECTOR,F8）：%s\n'
                         '请在宿主机执行：sudo amd-smi set --ptl-status 1 -g all && '
                         'sudo amd-smi set --ptl-format VECTOR,F8 -g all' % bad)
    say('[预检] 8 张 GPU PTL 均为 Enabled / VECTOR,F8。')


def gpu_processes():
    """返回 [(gpu, [进程标识, ...]), ...]；只统计真实进程。

    amd-smi 的 JSON 顶层可能是 list（新版本）也可能是 {'gpu_data': [...]}（旧版本），
    且空闲时 process_list 里仍有一个 {"process_info": "No running processes detected"}
    占位项，必须过滤掉。
    """
    out = subprocess.run(['amd-smi', 'process', '--json'], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    data = json.loads(out.stdout)
    if isinstance(data, dict):
        data = data.get('gpu_data', [])
    busy = []
    for gpu in data:
        found = []
        for item in gpu.get('process_list') or []:
            info = str(item.get('process_info', ''))
            if 'no running processes' in info.lower():
                continue
            pid = item.get('pid', item.get('process_id'))
            found.append(pid if pid is not None else (info or 'unknown'))
        if found:
            busy.append((gpu.get('gpu'), found))
    return busy


def check_gpus_idle():
    busy = gpu_processes()
    if busy is None:
        say('[预检] amd-smi process 不可用，跳过 GPU 占用检查。')
        return
    if busy:
        raise SystemExit('GPU 仍被占用，拒绝启动：%s\n请先停止其他服务后再执行。' % busy)
    say('[预检] 8 张 GPU 无占用进程。')


def validate_container(existing, image):
    config, host = existing['Config'], existing['HostConfig']
    env = dict(x.split('=', 1) for x in config.get('Env', []) if '=' in x)
    problems = []
    if existing['Image'] != image['Id']:
        problems.append('镜像 ID 不一致')
    if config.get('Cmd') != ['sleep', 'infinity']:
        problems.append('容器 Cmd 不是 sleep infinity')
    if config.get('WorkingDir') != ATOM_ROOT:
        problems.append('WorkingDir 不是 %s' % ATOM_ROOT)
    devices = {(d['PathOnHost'], d['PathInContainer']) for d in host.get('Devices', [])}
    if devices != {('/dev/kfd', '/dev/kfd'), ('/dev/dri', '/dev/dri')}:
        problems.append('设备映射不一致')
    if host.get('NetworkMode') != 'host' or host.get('IpcMode') != 'host':
        problems.append('network/IPC 模式不是 host')
    mounts = {m['Source']: m['Destination'] for m in existing.get('Mounts', [])}
    if mounts.get(MODEL_DIR) != '/data/models' or mounts.get(RESULT_DIR) != '/data/results':
        problems.append('挂载不一致：%s' % mounts)
    return problems, env


def effective_atom_tree(container):
    result = subprocess.run(
        ['docker', 'exec', '-w', ATOM_ROOT, container, '/opt/venv/bin/python',
         '-c', 'import atom; print(atom.__file__)'],
        capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def push_inner_script():
    subprocess.run(['docker', 'exec', '-i', CONTAINER, 'bash', '-c',
                    'cat > %s && chmod +x %s' % (INNER_SCRIPT, INNER_SCRIPT)],
                   input=INNER, text=True, check=True)


# ---------------------------------------------------------------- dry-run
if MODE == '--dry-run':
    say('# 1) 容器（不存在时创建；存在则复用）')
    say(shlex.join(RUN))
    say('')
    say('# 2) 写入容器内的启动脚本 ' + INNER_SCRIPT)
    say(INNER.rstrip())
    say('')
    say('# 3) 启动服务')
    say('docker exec -d %s bash %s' % (CONTAINER, INNER_SCRIPT))
    raise SystemExit(0)

# ---------------------------------------------------------------- preflight
image = docker_json('image', 'inspect', IMAGE)[0]
found = subprocess.run(['docker', 'container', 'inspect', CONTAINER], capture_output=True, text=True)
existing = json.loads(found.stdout)[0] if found.returncode == 0 else None
problems = []
if existing:
    problems, _ = validate_container(existing, image)

if MODE == '--observe':
    if not existing or not existing['State']['Running']:
        raise SystemExit('容器未在运行：%s；--observe 不会启动服务。' % CONTAINER)
    if not inner_alive():
        raise SystemExit('容器 %s 在运行，但内部服务进程未运行；--observe 不会启动服务。' % CONTAINER)
elif existing and problems:
    raise SystemExit('容器 %s 已存在但配置不匹配，拒绝复用：%s\n'
                     '请改名或先删除：docker rm -f %s' % (CONTAINER, '、'.join(problems), CONTAINER))
elif existing:
    tree = effective_atom_tree(CONTAINER) if existing['State']['Running'] else None
    if tree and tree != ATOM_ROOT + '/atom/__init__.py':
        raise SystemExit('容器内 atom 实际解析到 %s，期望 %s/atom/__init__.py，拒绝复用。'
                         % (tree, ATOM_ROOT))
    if not existing['State']['Running']:
        if inner_pid() is not None:
            raise SystemExit('容器已停止但存在 PID 文件，请人工确认后处理。')
        say('容器 %s 已存在且配置一致，直接启动。' % CONTAINER)
        docker_out('start', CONTAINER)
    else:
        say('容器 %s 已存在且配置一致，跳过 GPU 预检。' % CONTAINER)

if MODE == '--check':
    try:
        ready_once()
    except Exception as exc:
        raise SystemExit('服务未就绪：%s' % exc)
    verify_effective_config()
    print_usage()
    raise SystemExit(0)

if MODE == '--start' and not existing:
    if peer_running():
        raise SystemExit('对端服务 %s（%s）正在运行，占满 8 张 GPU 与端口 %d。\n'
                         '请先停止它：docker exec %s bash -c \'kill "$(cat %s)"\''
                         % (PEER_CONTAINER, PEER_SERVED, PORT, PEER_CONTAINER, PEER_PIDFILE))
    check_ptl()
    check_gpus_idle()
    if not port_free():
        raise SystemExit('端口 %d 已被占用，拒绝启动。' % PORT)
    if not os.path.isdir(os.path.join(MODEL_DIR, 'GLM-5.2-FP8')):
        raise SystemExit('模型目录不存在：%s' % os.path.join(MODEL_DIR, 'GLM-5.2-FP8'))
    subprocess.run(['mkdir', '-p', RESULT_DIR], check=True)
    say('[预检] 端口 %d 空闲，开始创建容器。' % PORT)
    docker_out(*RUN[1:])

# ---------------------------------------------------------------- start server
if MODE == '--start' and not inner_alive():
    push_inner_script()
    result = subprocess.run(['docker', 'exec', CONTAINER, 'bash', INNER_SCRIPT],
                            capture_output=True, text=True)
    if result.returncode == 3:
        say('服务进程已在运行，跳过启动。')
    elif result.returncode != 0:
        raise SystemExit('容器内启动失败：' + (result.stderr or result.stdout).strip())
    else:
        say('[启动] ' + result.stdout.strip())

# ---------------------------------------------------------------- wait ready
try:
    ready_once()
except Exception:
    pass
else:
    verify_effective_config()
    print_usage()
    raise SystemExit(0)

say('[启动监视] %s；容器 %s；等待上限 %d 秒。' % (SERVED, CONTAINER, TIMEOUT))
say('[完整日志] docker exec %s tail -f %s' % (CONTAINER, LOG))
logs = subprocess.Popen(['docker', 'exec', CONTAINER, 'tail', '-F', '-n', '80', LOG],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')


def forward(stream):
    for line in stream:
        if KEY_LOG.search(line):
            say('[日志] ' + line.rstrip()[:600])


threading.Thread(target=forward, args=(logs.stdout,), daemon=True).start()
begin = time.monotonic()
last_error = '等待容器内服务启动'
last_hb = -30.0
try:
    while time.monotonic() - begin < TIMEOUT:
        if not subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', CONTAINER],
                              capture_output=True, text=True).stdout.strip() == 'true':
            raise SystemExit('容器已退出：%s；请检查 docker logs %s' % (CONTAINER, CONTAINER))
        if not inner_alive():
            subprocess.run(['docker', 'exec', CONTAINER, 'tail', '-n', '40', LOG], check=False)
            raise SystemExit('容器内服务进程已退出；日志：%s' % LOG)
        try:
            ready_once()
        except Exception as exc:
            last_error = str(exc)
        else:
            verify_effective_config()
            print_usage()
            raise SystemExit(0)
        elapsed = time.monotonic() - begin
        if elapsed - last_hb >= 30:
            say('[等待 %.0fs] %s' % (elapsed, last_error))
            last_hb = elapsed
        time.sleep(3)
    raise SystemExit('等待 %d 秒仍未就绪：%s；容器保留，请检查 %s' % (TIMEOUT, last_error, LOG))
except KeyboardInterrupt:
    raise SystemExit(130)
finally:
    if logs.poll() is None:
        logs.terminate()
        try:
            logs.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logs.kill()
PY
