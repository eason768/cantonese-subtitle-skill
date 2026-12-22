"""Offline SenseVoiceSmall recognition; output clips for the local aligner."""
import json
import os
import re
import sys
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['MODELSCOPE_OFFLINE'] = '1'

import numpy as np
from funasr import AutoModel


def main():
    model_path, samples, output = sys.argv[1:]
    audio = np.load(samples, mmap_mode='r')
    model = AutoModel(model=model_path, device='cpu', disable_update=True, disable_pbar=True)
    clips = []
    first = 0
    while first < len(audio):
        last = min(first + 26 * 16000, len(audio))
        if last < len(audio):
            window = audio[last-4*16000:last].reshape(-1, 320)
            last -= (len(window) - int(np.argmin(np.mean(window**2, axis=1)))) * 320
        result = model.generate(input=np.asarray(audio[first:last], dtype=np.float32),
                                data_type='sound', fs=16000, language='yue',
                                use_itn=False, disable_pbar=True)
        if not result or 'text' not in result[0]:
            raise ValueError('SenseVoice 未返回识别文本')
        text = re.sub(r'<\|[^|]*\|>', '', result[0]['text']).strip()
        clips.append([first, last, text])
        first = last
    Path(output).write_text(json.dumps(clips, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
