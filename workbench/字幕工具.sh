#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
venv="$root/.venv"
if [[ ! -f "$venv/.ready" ]]; then
  python="${CANTONESE_PYTHON:-}"
  if [[ -z "$python" ]]; then
    for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
      if command -v "$candidate" >/dev/null 2>&1; then
        python="$candidate"; break
      fi
    done
  fi
  if [[ -z "$python" ]]; then
    echo '未找到 Python 3.10–3.13，请先安装 Python。' >&2
    exit 1
  fi
  "$python" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 13), "需要 Python 3.10–3.13"'
  "$python" -m venv "$venv"
  "$venv/bin/python" -m pip install 'mlx-whisper==0.4.3' 'mlx==0.32.5' 'pycantonese==5.0.0' 'opencc-python-reimplemented==0.1.7' 'imageio-ffmpeg==0.8.2'
  touch "$venv/.ready"
fi
exec "$venv/bin/python" "$root/subtitle.py" "$@"
