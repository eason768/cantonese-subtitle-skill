#!/usr/bin/env python3
"""Transcribe a short Cantonese clip with the local SenseVoice model."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('MODELSCOPE_OFFLINE', '1')

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess


def main():
    parser = argparse.ArgumentParser(description='SenseVoiceSmall 本地粤语短音频转写')
    parser.add_argument('audio', type=Path)
    parser.add_argument('--model', type=Path, default=Path.home()/'Downloads/粤语字幕工具/models/SenseVoiceSmall')
    args = parser.parse_args()
    if not args.audio.is_file():
        parser.error('找不到音频文件')
    model = AutoModel(model=str(args.model.expanduser()), device='cpu', disable_update=True)
    result = model.generate(input=str(args.audio), language='yue', use_itn=False)
    if not result:
        raise RuntimeError('模型没有返回转写结果')
    print(rich_transcription_postprocess(result[0]['text']))


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit('SenseVoice 转写失败：'+str(error))
