"""Offline Qwen recognition in its separate MLX environment."""
import json
import sys

import numpy as np
from mlx_audio.stt.utils import load_model


def recognize(audio, model, hotwords=None):
    clips = []
    start = 0
    # Prefer low-energy boundaries for long recordings.
    while start < len(audio):
        end = min(start + 26 * 16000, len(audio))
        if end < len(audio):
            window = audio[end-4*16000:end].reshape(-1, 320)
            end -= (len(window) - int(np.argmin(np.mean(window**2, axis=1)))) * 320
        result = model.generate(np.array(audio[start:end]), language='Cantonese',
                                system_prompt='', temperature=0, **({'hotwords': hotwords} if hotwords else {}))
        clips.append([start, end, result.text])
        start = end
    return clips


def align(audio, model, clips):
    output = []
    for first, last, text in clips:
        words = []
        if any(c.isalnum() for c in text):
            token_text = ''.join(c if c.isalnum() or c == "'" else ' ' for c in text)
            items = model.generate(np.array(audio[first:last]), text=token_text, language='Cantonese')
            cursor = 0
            for item in items:
                pos = text.find(item.text, cursor)
                if pos < 0:
                    raise ValueError('对齐分词与原文不符：' + item.text)
                if words:
                    words[-1][0] += text[cursor:pos]
                prefix = '' if words else text[:pos]
                cursor = pos + len(item.text)
                start = min(last/16000, first/16000 + max(0, item.start_time))
                end = min(last/16000, first/16000 + max(item.start_time, item.end_time))
                words.append([prefix + item.text, start, max(start,end), None])
            if words:
                words[-1][0] += text[cursor:]
        output.append(words)
    return output


if __name__ == '__main__':
    operation, path, samples, output, *args = sys.argv[1:]
    audio = np.load(samples, mmap_mode='r')
    model = load_model(path)
    if operation == 'recognize':
        result = recognize(audio, model, json.loads(args[0]) if args else None)
    else:
        with open(args[0], encoding='utf-8') as f:
            result = align(audio, model, json.load(f))
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)
