#!/usr/bin/env python3
"""Install official SenseVoiceSmall and an isolated CPU runtime."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

FILES = ['model.pt', 'config.yaml', 'configuration.json', 'am.mvn', 'chn_jpn_yue_eng_ko_spectok.bpe.model']


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def main():
    parser = argparse.ArgumentParser(description='安装或检查 SenseVoiceSmall 原版')
    parser.add_argument('--base', type=Path, help='安装根目录，默认使用工作台已配置模型目录的上级目录')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--models-dir', type=Path, help='模型总目录')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = root/'workbench/models-path.json'
    configured = json.loads(config.read_text(encoding='utf-8')).get('models_dir') if config.is_file() else None
    models_dir = Path(args.models_dir or os.environ.get('CANTONESE_MODELS') or configured or Path.home()/'Downloads/粤语字幕工具/models').expanduser().resolve()
    base = args.base.expanduser().resolve() if args.base else models_dir.parent
    if args.base:
        models_dir = base/'models'
    runtime = base/'runtimes/sensevoice'
    python = runtime/'bin/python'
    dest = models_dir/'SenseVoiceSmall'
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        parser.error('当前安装路径仅在 Apple 芯片 Mac 验证')
    missing = [name for name in FILES if not (dest/name).is_file() or (dest/name).stat().st_size == 0]
    if not missing and (dest/'model.pt').stat().st_size < 800_000_000:
        missing.append('model.pt（文件不完整）')
    if args.check:
        runtime_ok = False
        if python.is_file():
            try:
                result = subprocess.run([str(python), '-c',
                    'import importlib.util,sys; sys.exit(not all(importlib.util.find_spec(n) for n in ("funasr","torch","torchaudio")))'],
                    capture_output=True, timeout=30)
                runtime_ok = result.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                pass
        print('运行环境：', python if runtime_ok else '未安装或依赖不完整')
        print('模型：', dest if not missing else '缺失或损坏：' + '、'.join(missing))
        aligner = subprocess.run([sys.executable, str(root/'scripts/setup.py'),
                                  '--check', '--model', 'aligner', '--models-dir', str(models_dir)])
        return 0 if runtime_ok and not missing and aligner.returncode == 0 else 1
    if not (3,10) <= sys.version_info[:2] <= (3,13):
        parser.error('需要 Python 3.10–3.13')
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if runtime.exists() and not python.is_file():
        backup = runtime.with_name(runtime.name+'.修复前-'+time.strftime('%Y%m%d-%H%M%S'))
        if backup.exists():
            raise RuntimeError('备份目录已存在：'+str(backup))
        runtime.rename(backup)
        print('已保留原环境：', backup, flush=True)
    if not python.exists():
        run(sys.executable, '-m', 'venv', runtime)
    run(python, '-m', 'pip', 'install', 'funasr', 'torch', 'torchaudio', 'huggingface_hub[hf_xet]')
    if missing:
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [python, '-m', 'huggingface_hub.cli.hf', 'download', 'FunAudioLLM/SenseVoiceSmall',
               *FILES, '--local-dir', dest]
        run(*cmd)
    missing = [name for name in FILES if not (dest/name).is_file() or (dest/name).stat().st_size == 0]
    if missing or (dest/'model.pt').stat().st_size < 800_000_000:
        raise RuntimeError('模型下载不完整：'+', '.join(missing))
    run(python, '-c', 'import funasr, torch, torchaudio; print("SenseVoice 依赖加载成功")')
    print('检查并安装工作台所需的千问对齐器及其运行环境。', flush=True)
    run(sys.executable, root/'scripts/setup.py', '--model', 'aligner',
        '--models-dir', models_dir)
    print('运行环境：', python, '\n模型目录：', dest, flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit('SenseVoice 安装未完成：'+str(error))
