#!/usr/bin/env python3
"""Inspect and repair isolated runtimes and selected model weights."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / 'workbench'
MODELS = {
    'qwen': [('mlx-community/Qwen3-ASR-1.7B-4bit', 'Qwen3-ASR-1.7B-4bit', 'model.safetensors'),
             ('Qwen/Qwen3-ForcedAligner-0.6B', 'Qwen3-ForcedAligner-0.6B', 'model.safetensors')],
    'aligner': [('Qwen/Qwen3-ForcedAligner-0.6B', 'Qwen3-ForcedAligner-0.6B', 'model.safetensors')],
    'whisper': [('mlx-community/whisper-large-v3-turbo-q4', 'whisper-large-v3-turbo-q4', 'weights.npz')],
    'alvanlii': [('alvanlii/whisper-small-cantonese', 'alvanlii-whisper-small-cantonese', 'weights.npz')],
}
BASE_MODULES = ['mlx_whisper', 'mlx', 'pycantonese', 'opencc', 'imageio_ffmpeg', 'huggingface_hub']
QWEN_MODULES = ['mlx_audio', 'mlx', 'transformers', 'safetensors']


def call(args):
    subprocess.run([str(x) for x in args], check=True)


def runtime_status(venv, modules):
    python = venv / 'bin/python'
    if not python.exists():
        return '未安装或 Python 路径失效'
    code = ('import importlib.util,sys; names='+repr(modules)+';'
            'missing=[n for n in names if importlib.util.find_spec(n) is None];'
            'print(",".join(missing));sys.exit(bool(missing))')
    try:
        result = subprocess.run([str(python), '-c', code], capture_output=True, text=True, timeout=30)
        if result.returncode:
            return '缺少依赖或环境不可用：' + (result.stdout.strip() or result.stderr.strip()[-300:])
        pip = subprocess.run([str(python), '-m', 'pip', 'check'], capture_output=True, text=True, timeout=60)
        if pip.returncode:
            return '依赖版本冲突：' + (pip.stdout.strip() or pip.stderr.strip())[-500:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return '环境无法启动：' + str(exc)
    return None


def model_status(dest, weight):
    config, weights = dest / 'config.json', dest / weight
    if not dest.exists():
        return '未安装'
    try:
        data = json.loads(config.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not data:
            return '配置为空或格式错误'
        if weight == 'weights.npz':
            with zipfile.ZipFile(weights) as z:
                names = set(z.namelist())
                if not any('decoder.token_embedding.weight' in n for n in names):
                    return '权重缺少必要张量'
                bad = z.testzip()
                if bad:
                    return '权重校验失败：' + bad
        else:
            import struct
            with weights.open('rb') as f:
                raw = f.read(8)
                if len(raw) != 8:
                    return '权重文件不完整'
                size = struct.unpack('<Q', raw)[0]
                if not 2 <= size <= min(weights.stat().st_size - 8, 100_000_000):
                    return '权重文件头无效'
                header = json.loads(f.read(size))
                if not isinstance(header, dict) or not any(k != '__metadata__' for k in header):
                    return '权重缺少张量'
                end = max((v['data_offsets'][1] for k,v in header.items() if k != '__metadata__'), default=0)
                if end > weights.stat().st_size - 8 - size:
                    return '权重文件被截断'
            for filename in ('tokenizer_config.json', 'vocab.json', 'merges.txt', 'preprocessor_config.json'):
                if not (dest / filename).is_file():
                    return '缺少 ' + filename
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        return '模型文件不完整或无效：' + str(exc)
    return None


def backup_path(path):
    candidate = path.with_name(path.name + '.修复前-' + time.strftime('%Y%m%d-%H%M%S'))
    suffix = 1
    while candidate.exists():
        candidate = path.with_name(path.name + '.修复前-' + time.strftime('%Y%m%d-%H%M%S') + '-' + str(suffix))
        suffix += 1
    path.rename(candidate)
    print('原目录已保留：', candidate, flush=True)


def environment(venv, requirements, modules):
    python = venv / 'bin/python'
    if venv.exists():
        try:
            check = subprocess.run([str(python), '-c', 'import sys; print(sys.version)'],
                                   capture_output=True, timeout=30)
            healthy_python = check.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            healthy_python = False
        if not healthy_python:
            backup_path(venv)
    if not python.exists():
        call([sys.executable, '-m', 'venv', venv])
    pip_check = subprocess.run([str(python), '-m', 'pip', '--version'], capture_output=True)
    if pip_check.returncode:
        call([python, '-m', 'ensurepip', '--upgrade'])
    call([python, '-m', 'pip', 'install', *requirements])
    problem = runtime_status(venv, modules)
    if problem:
        print('依赖仍异常，尝试重新安装：', problem, flush=True)
        call([python, '-m', 'pip', 'install', '--force-reinstall', *requirements])
        problem = runtime_status(venv, modules)
    if problem:
        raise RuntimeError(str(venv) + ' 修复后仍不可用：' + problem)
    return python


def main():
    parser = argparse.ArgumentParser(description='检查、安装及修复粤语字幕工作台')
    parser.add_argument('--check', action='store_true', help='只检查，不安装')
    parser.add_argument('--model', choices=list(MODELS), help='选择要安装或检查的模型；检查模式缺省列出全部')
    parser.add_argument('--models-dir', type=Path, default=None)
    args = parser.parse_args()
    config = APP/'models-path.json'
    configured = json.loads(config.read_text()).get('models_dir') if config.is_file() else None
    directory = Path(args.models_dir or os.environ.get('CANTONESE_MODELS') or configured or Path.home()/'Downloads/粤语字幕工具/models').expanduser().resolve()
    print('系统：', platform.system(), platform.machine(), '| Python', platform.python_version())
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        print('当前版本需要 Apple 芯片 Mac；其他平台尚未适配')
        return 2
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        print('需要 Python 3.10–3.13')
        return 2
    if args.check:
        print('模型目录：', directory)
        issues = False
        environments = [('基础环境', APP/'.venv', BASE_MODULES)]
        if not args.model or args.model in ('qwen', 'aligner'):
            environments.append(('千问环境', APP/'.venv-qwen', QWEN_MODULES))
        for name, venv, modules in environments:
            problem=runtime_status(venv,modules)
            issues = issues or bool(problem)
            print(('待处理' if problem else '正常') + ' · ' + name + ((' · '+problem) if problem else ''))
        for key in ([args.model] if args.model else MODELS):
            for _, name, weight in MODELS[key]:
                problem=model_status(directory/name,weight)
                issues = issues or bool(problem)
                print(('待处理' if problem else '正常') + ' · ' + name + ((' · '+problem) if problem else ''))
        existing=directory
        while not existing.exists() and existing!=existing.parent:
            existing=existing.parent
        print('磁盘可用：%.1f GiB' % (shutil.disk_usage(existing).free/1024**3))
        return 1 if issues else 0
    if not args.model:
        parser.error('安装或修复时必须用 --model 指定模型')
    base = environment(APP/'.venv', ['mlx-whisper==0.4.3', 'mlx==0.32.5', 'pycantonese==5.0.0', 'opencc-python-reimplemented==0.1.7', 'imageio-ffmpeg==0.8.2', 'huggingface_hub[hf_xet]'], BASE_MODULES)
    if args.model in ('qwen', 'aligner'):
        environment(APP/'.venv-qwen', ['mlx-audio==0.6.12'], QWEN_MODULES)
    directory.mkdir(parents=True, exist_ok=True)
    for repo, name, weight in MODELS[args.model]:
        dest = directory / name
        problem = model_status(dest, weight)
        if not problem:
            print('复用已有模型：', dest, flush=True)
            continue
        staging = directory / ('.'+name+'.download')
        staging.mkdir(exist_ok=True)
        download = [base, '-m', 'huggingface_hub.cli.hf', 'download', repo, '--local-dir', staging]
        if args.model == 'alvanlii':
            download += ['--include', 'ggml-model.bin']
        print('下载或恢复：', repo, flush=True)
        call(download)
        if args.model == 'alvanlii':
            call([base, ROOT/'scripts/convert_alvan.py', staging])
        problem = model_status(staging, weight)
        if problem:
            raise RuntimeError('下载或转换后模型检查未通过：'+problem)
        if dest.exists():
            backup_path(dest)
        staging.rename(dest)
        if args.model == 'alvanlii':
            (dest/'ggml-model.bin').unlink(missing_ok=True)
        print('模型安装完成：', dest, flush=True)
    (APP/'.venv/.ready').touch()
    config.write_text(json.dumps({'models_dir': str(directory)}, ensure_ascii=False)+'\n')
    print('安装完成。模型目录：', directory, flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
        sys.exit('安装未完成：'+str(exc))
