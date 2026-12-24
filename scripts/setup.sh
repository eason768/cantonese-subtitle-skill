#!/usr/bin/env bash
set -eu
script_dir="$(cd "$(dirname "$0")" && pwd)"
# Reuse the workbench interpreter even when it is not on the shell PATH.
existing_python="$script_dir/../workbench/.venv/bin/python"
if [[ -x "$existing_python" ]] && "$existing_python" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' >/dev/null 2>&1; then
  exec "$existing_python" "$script_dir/setup.py" "$@"
fi
for candidate in python3.13 python3.12 python3.11 python3.10; do
  if command -v "$candidate" >/dev/null 2>&1; then
    exec "$candidate" "$script_dir/setup.py" "$@"
  fi
done
if [[ " $* " == *" --check "* ]]; then
  echo '未找到 Python 3.10–3.13；检查模式不会安装。请安装 Python 后再次检查。' >&2
  exit 1
fi
if command -v brew >/dev/null 2>&1; then
  echo '未找到 Python 3.10–3.13，使用 Homebrew 安装 Python 3.12。'
  brew install python@3.12
  exec "$(brew --prefix python@3.12)/bin/python3.12" "$script_dir/setup.py" "$@"
fi
echo '未找到 Python 3.10–3.13 或 Homebrew。请先安装 Python 3.12：https://www.python.org/downloads/macos/' >&2
exit 1
