#!/usr/bin/env python3
"""Create an optional Mac double-click launcher for this Skill's workbench."""
import argparse
import os
from pathlib import Path
import shlex
import sys


def create_launcher(output, workbench_script):
    output = Path(output).expanduser().absolute()
    script = Path(workbench_script).expanduser().resolve(strict=True)
    if not script.is_file():
        raise ValueError('工作台启动脚本不存在：' + str(script))
    if not output.parent.is_dir():
        raise ValueError('目标文件夹不存在：' + str(output.parent))
    quoted = shlex.quote(str(script))
    body = ('#!/bin/bash\n'
            '# 此文件由粤语字幕 Skill 生成；移动 Skill 后请重新生成。\n'
            f'if [ ! -f {quoted} ]; then\n'
            "  printf '%s\\n' '找不到工作台，请让 AI 重新生成启动入口。' >&2\n"
            '  exit 1\n'
            'fi\n'
            f'exec /bin/bash {quoted} web\n')
    try:
        fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
    except FileExistsError as error:
        raise ValueError('目标文件已存在，未覆盖：' + str(output)) from error
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(body)
            f.flush()
            os.fchmod(f.fileno(), 0o755)
    except BaseException:
        try:
            output.unlink()
        except OSError:
            pass
        raise
    return output


def main():
    skill_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description='生成 Mac 工作台双击启动文件')
    parser.add_argument('--output', type=Path,
                        default=skill_root/'打开粤语字幕工作台.command',
                        help='启动文件的完整路径，默认保存在当前 Skill 文件夹')
    args = parser.parse_args()
    script = skill_root/'workbench'/'字幕工具.sh'
    result = create_launcher(args.output, script)
    print('已创建双击启动文件：', result)
    print('双击它可自行打开工作台；也可以请 AI 打开工作台。')
    print('如果移动或删除 Skill 文件夹，请重新生成该入口。')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit('创建启动入口失败：' + str(exc))
