"""Whisper and Alvanlii inference and reference alignment."""
import difflib
import re

HAN = re.compile(r'[\u3400-\u9fff]')
PUNCT = '，。！？；、,.!?; '

def coverage_hint(anchors, index, guess):
    return index in anchors and abs(anchors[index]-guess) < .03


def align(audio, lines, words, model_path, language, cue, validate):
    import mlx.core as mx
    import numpy as np
    from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim
    from mlx_whisper.transcribe import ModelHolder
    from mlx_whisper.timing import find_alignment
    from mlx_whisper.tokenizer import get_tokenizer

    heard = [(c, start, end) for text, start, end, _ in words for c in HAN.findall(text)]
    expected = [HAN.findall(line) for line in lines]
    counts = np.cumsum([0] + [len(s) for s in expected])
    if not heard or counts[-1] == 0 or any(not s for s in expected):
        raise ValueError('對齊需要可辨識的粵語歌聲或口播，以及每行至少一個漢字的文本')
    matcher = difflib.SequenceMatcher(None, sum(expected, []), [w[0] for w in heard], autojunk=False)
    anchors = {i+k: heard[j+k][1] for i,j,n in matcher.get_matching_blocks() for k in range(n)}
    if not anchors:
        raise ValueError('錄音與提供的文本缺少可用的匹配字')
    duration = len(audio) / 16000
    starts = np.interp(counts[:-1], [-1, *anchors, counts[-1]],
                       [heard[0][1], *anchors.values(), duration])
    model = ModelHolder.get_model(str(model_path), mx.float16)
    tokenizer = get_tokenizer(True, num_languages=model.num_languages, language=language, task='transcribe')
    result = []
    for i, line in enumerate(lines):
        guess = float(starts[i])
        left = max(0, guess-1.65, result[-1]['end'] if result else 0)
        next_guess = float(starts[i+1]) if i+1 < len(lines) else duration
        right = min(duration, max(guess+.6, min(guess+12, next_guess+.2)))
        if right-left < .12:
            raise ValueError(f'第 {i+1} 行找不到可用的聲音區間。請檢查文本順序或使用自動稿核對。')
        clip = audio[round(left*16000):round(right*16000)]
        mel = pad_or_trim(log_mel_spectrogram(clip, n_mels=model.dims.n_mels), 3000, axis=-2)
        tokens = tokenizer.encode(line)
        if len(tokens) > 160:
            raise ValueError(f'第 {i+1} 行太長，請先分成短句')
        timed = find_alignment(model, tokenizer, tokens, mel.astype(mx.float16), len(clip)//160)
        voiced = [w for w in timed if w.end>w.start and w.word.strip(PUNCT)]
        uncertain_onset = False
        if voiced:
            start = max(left, left+voiced[0].start)
            if start < guess-.55 and coverage_hint(anchors, counts[i], guess):
                start = max(left, guess-.12)
            first = voiced[0]
            # DTW can assign the window's leading accompaniment to its first token.
            # Keep a conservative lead-in and surface the estimate for review.
            if first.start <= .04 and first.end-first.start > .78 and len(voiced)>1:
                lead = min(.66, first.end-.67)
                start = max(start, left+lead)
                uncertain_onset = True
            end = min(right, left+voiced[-1].end+.12)
            confidence = sum(w.probability for w in voiced)/len(voiced)
        else:
            start, end, confidence = max(left, min(guess, right-.12)), right, 0
        coverage = sum(k in anchors for k in range(counts[i], counts[i+1]))/len(expected[i])
        word_times = [(w.word, left+w.start, left+w.end, w.probability) for w in timed]
        result.append(cue(line, start, max(start+.03, end),
                          uncertain_onset or confidence < .55 or coverage < .7, word_times))
    for current, following in zip(result, result[1:]):
        current['end'] = min(current['end'], following['start'])
    validate(result, duration)
    return result


def transcribe(audio, model_path, language, alvanlii, hotwords, lines, units, segment_words, cue, validate):
    import mlx_whisper
    prompt = '以下是粵語口播的逐字稿，保留佢、唔、喺、嘅等粵語用字。'
    initial_prompt = None if alvanlii else prompt
    if hotwords:
        keywords = '詞語：' + '、'.join(hotwords)
        initial_prompt = (initial_prompt + keywords) if initial_prompt else keywords
    data = mlx_whisper.transcribe(audio, path_or_hf_repo=str(model_path), language=language,
                                 word_timestamps=True, condition_on_previous_text=True,
                                 initial_prompt=initial_prompt, verbose=None)
    words = list(units(data['segments']))
    return (align(audio, lines, words, model_path, language, cue, validate) if lines
            else segment_words(words, len(audio)/16000, fit_vertical=alvanlii))
