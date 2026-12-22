"""Local Cantonese transcription, review, and subtitle export."""
import argparse
import difflib
from functools import lru_cache
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_model_config = Path(__file__).with_name('models-path.json')
_configured_models = json.loads(_model_config.read_text(encoding='utf-8')).get('models_dir') if _model_config.is_file() else None
MODEL_ROOT = Path(os.environ.get('CANTONESE_MODELS') or _configured_models or Path.home() / 'Downloads/粤语字幕工具/models').expanduser()
MODEL = MODEL_ROOT / 'whisper-large-v3-turbo-q4'
ALVANLII_MODEL = MODEL.with_name('alvanlii-whisper-small-cantonese')
QWEN_MODEL = MODEL.with_name('Qwen3-ASR-1.7B-4bit')
SENSEVOICE_MODEL = MODEL.with_name('SenseVoiceSmall')


def resolve_model(preset):
    if preset in (None, 'auto'):
        preset = 'qwen'
    if preset == 'qwen':
        return QWEN_MODEL
    if preset == 'sensevoice':
        return SENSEVOICE_MODEL
    if preset == 'alvanlii':
        return ALVANLII_MODEL
    if preset == 'default':
        return Path(os.environ.get('CANTONESE_MODEL', MODEL)).expanduser()
    return Path(preset).expanduser()


HAN = re.compile(r'[\u3400-\u9fff]')
PUNCT = '，。！？；、,.!?; '


@lru_cache(maxsize=1)
def particle_reference():
    return json.loads(Path(__file__).with_name('particle_readings.json').read_text(encoding='utf-8'))


def romanize(text):
    import pycantonese
    entries = particle_reference()['entries']
    readings = []
    offset = 0
    for word, reading in pycantonese.characters_to_jyutping(text):
        # PyCantonese may omit whitespace between its returned tokens.
        start = text.find(word, offset)
        if start >= 0:
            offset = start+len(word)
        if not reading:
            readings.extend(re.findall(r'[^\s，。！？；、,.!?;]+', word))
            continue
        syllables = reading.split()
        if start >= 0 and len(word) == len(syllables):
            for index, char in enumerate(word):
                entry = entries.get(char)
                if not entry:
                    continue
                position = start+index
                # Default applies to a standalone particle. Preserve dictionary compounds.
                if len(word) == 1:
                    syllables[index] = entry['default']
                for rule in entry.get('rules', []):
                    if (re.search(rule.get('before', ''), text[:position]) and
                            re.search(rule.get('after', ''), text[position+1:])):
                        syllables[index] = rule['reading']
                        break
        readings.extend(syllables)
    return ' '.join(readings)


@lru_cache(maxsize=1)
def converter():
    from opencc import OpenCC
    return OpenCC('s2hk')


def traditional(text):
    return converter().convert(text).translate(str.maketrans({'温':'溫','説':'說','兑':'兌','脱':'脫'}))


def decode_audio(path):
    import numpy as np
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    command = [ffmpeg, '-nostdin', '-v', 'error', '-i', str(path), '-vn', '-ac', '1',
               '-ar', '16000', '-f', 'f32le', 'pipe:1']
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise ValueError('無法讀取音訊：' + result.stderr.decode(errors='replace'))
    audio = np.frombuffer(result.stdout, dtype='<f4')
    if not audio.size:
        raise ValueError('音訊檔沒有可用的音軌')
    return audio


def units(segments):
    for segment in segments:
        for word in segment.get('words', []):
            text = traditional(word['word'])
            if text.strip():
                yield (text, word['start'], word['end'], word['probability'])


def cue(text, start, end, review=False, words=()):
    word_times = [
        dict(text=word.strip(), start=round(float(onset), 3), end=round(float(offset), 3),
             confidence=None if probability is None else round(float(probability), 6), review=bool(review or (probability is not None and probability < .45) or round(float(onset), 3) >= round(float(offset), 3)))
        for word, onset, offset, probability in words if word.strip()
    ]
    return dict(text=text, jyutping=romanize(text), start=round(start, 3),
                end=round(end, 3), review=bool(review), words=word_times)


def segment_words(words, duration, fit_vertical=False):
    rows = []
    group = []
    limit = 15
    for word in words:
        candidate = ''.join(item[0] for item in group) + word[0]
        too_wide = fit_vertical and max(map(len, wrap(romanize(candidate)))) > 37
        if group and (too_wide or word[1] - group[-1][2] > .43
                      or len(candidate) > limit
                      or group[-1][0].strip().endswith(tuple('。！？!?；'))
                      or word[2] - group[0][1] > 5):
            rows.append(group)
            group = []
        group.append(word)
    if group:
        rows.append(group)
    result = []
    for i, group in enumerate(rows):
        start = max(0, group[0][1], result[-1]['end'] if result else 0)
        end = min(duration, group[-1][2] + .12)
        if i+1 < len(rows):
            end = min(end, rows[i+1][0][1])
        text = ''.join(x[0] for x in group).strip()
        if end - start >= .045 and text.strip(PUNCT):
            result.append(cue(text, start, end, any(x[3] is not None and x[3] < .45 for x in group), group))
    return result


def coverage_hint(anchors, index, guess):
    return index in anchors and abs(anchors[index]-guess) < .03


def align(audio, lines, words, model_path, language):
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


def qwen_rows(audio, model_path, lines, hotwords=None, sensevoice=False):
    import numpy as np
    root = Path(__file__).resolve().parent
    aligner = model_path.with_name('Qwen3-ForcedAligner-0.6B')
    if sensevoice and (not (aligner/'model.safetensors').is_file() or
                       not (root/'.venv-qwen/bin/python').is_file()):
        raise ValueError('SenseVoice 需要千问对齐模型和独立对齐环境，请运行 Skill 的 SenseVoice 安装脚本')
    with tempfile.TemporaryDirectory(prefix='qwen-asr-') as tmp:
        samples, output, jobs = [Path(tmp)/name for name in ('audio.npy','result.json','clips.json')]
        np.save(samples, audio)

        def run(operation, model, clips=None):
            args = [root/'.venv-qwen/bin/python', root/'qwen_worker.py', operation, model, samples, output]
            if clips is not None:
                jobs.write_text(json.dumps(clips, ensure_ascii=False), encoding='utf-8')
                args.append(jobs)
            if operation == 'recognize' and hotwords:
                args.append(json.dumps(hotwords, ensure_ascii=False))
            proc = subprocess.run(args, capture_output=True, text=True,
                                  env={**os.environ, 'HF_HUB_OFFLINE':'1'})
            if proc.returncode:
                raise ValueError('千问处理失败：' + proc.stderr[-1200:])
            return json.loads(output.read_text(encoding='utf-8'))

        if sensevoice:
            runtime = Path(os.environ.get('CANTONESE_SENSEVOICE_PYTHON',
                           str(model_path.parent.parent/'runtimes/sensevoice/bin/python'))).expanduser()
            if not runtime.is_file():
                raise ValueError(f'找不到 SenseVoice 运行环境：{runtime}')
            if not (model_path/'model.pt').is_file():
                raise ValueError(f'找不到 SenseVoice 模型：{model_path}')
            proc = subprocess.run([runtime, root/'sensevoice_worker.py', model_path, samples, output],
                                  capture_output=True, text=True,
                                  env={**os.environ, 'HF_HUB_OFFLINE':'1','MODELSCOPE_OFFLINE':'1'})
            if proc.returncode:
                raise ValueError('SenseVoice 识别失败：'+proc.stderr[-1200:])
            clips = json.loads(output.read_text(encoding='utf-8'))
        else:
            clips = run('recognize', model_path)
        for clip in clips:
            clip[2] = traditional(clip[2].strip())
        groups = run('align', aligner, clips)
        words = [w for group in groups for w in group]
        duration = len(audio)/16000
        if not lines:
            return segment_words(words, duration, fit_vertical=True)
        # Anchor reference lines to recognized audio before forcing the edited text.
        heard = [(c.lower(), w[1], w[2]) for w in words for c in w[0] if c.isalnum()]
        chars = [[c.lower() for c in line if c.isalnum()] for line in lines]
        if not all(chars):
            raise ValueError('参考文本每行至少需要一个字词')
        counts = np.cumsum([0]+list(map(len,chars)))
        matcher = difflib.SequenceMatcher(None, sum(chars, []), [h[0] for h in heard], autojunk=False)
        anchors = {i+k:heard[j+k][1] for i,j,n in matcher.get_matching_blocks() for k in range(n)}
        if not anchors:
            raise ValueError('参考文本与音频没有匹配字词')
        boundaries = np.interp(counts, [-1,*anchors,counts[-1]], [0,*anchors.values(),duration])
        boundaries[0], boundaries[-1] = 0, duration
        if any(b-a < .03 for a,b in zip(boundaries,boundaries[1:])):
            raise ValueError('参考稿相邻句缺少可区分的声音边界，请扩大区间或合并短句')
        jobspec = [[round(a*16000),round(b*16000),line]
                   for a,b,line in zip(boundaries,boundaries[1:],lines)]
        groups = run('align', aligner, jobspec)
        rows = []
        for i,(line,group) in enumerate(zip(lines,groups)):
            if not group:
                raise ValueError(f'第 {i+1} 句缺少可对齐的字词')
            start,end = group[0][1],group[-1][2]
            if rows and rows[-1]['end'] > start:
                rows[-1]['end'] = round(start,3)
                rows[-1]['review'] = True
            uncertain = end-start < .02 or not any(j in anchors for j in range(counts[i],counts[i+1]))
            if end-start < .02:
                start,end = boundaries[i],boundaries[i+1]
            rows.append(cue(line,start,end,uncertain,group))
        validate(rows,duration)
        return rows


def normalize_hotwords(hotwords):
    if not isinstance(hotwords, list) or any(not isinstance(word, str) for word in hotwords):
        raise ValueError('热词必须为词语列表')
    words = list(dict.fromkeys(word.strip() for word in hotwords if word.strip()))
    if any('\n' in word or '\r' in word for word in words):
        raise ValueError('每个热词必须为单行文字')
    if len('，'.join(words).encode('utf-8')) > 4096:
        raise ValueError('热词内容超过 4 KB，请精简后再试')
    return words


def transcribe(path, model_path, reference='', time_range=None, hotwords=None):
    hotwords = normalize_hotwords(hotwords or [])
    model_path = model_path.resolve()
    alvanlii = model_path == ALVANLII_MODEL.resolve()
    qwen = model_path == QWEN_MODEL.resolve()
    sensevoice = model_path == SENSEVOICE_MODEL.resolve()
    if sensevoice and hotwords:
        raise ValueError('SenseVoice 当前不支持热词提示，请清空热词后识别')
    language = 'zh' if alvanlii else 'yue'
    if not (qwen or sensevoice) and not (model_path/'weights.npz').is_file() and not (model_path/'weights.safetensors').is_file():
        raise ValueError(f'找不到模型權重：{model_path}')
    import mlx_whisper
    audio = decode_audio(path)
    full_duration = len(audio)/16000
    offset = 0
    if time_range is not None:
        start, end = time_range
        if (not math.isfinite(start) or not math.isfinite(end) or
                not 0 <= start < end <= full_duration + .0005 or end-start < .2):
            raise ValueError('局部区间必须在音频范围内，且至少 0.2 秒')
        first, last = round(start*16000), round(end*16000)
        offset = first/16000
        audio = audio[first:last]
    prompt = '以下是粵語口播的逐字稿，保留佢、唔、喺、嘅等粵語用字。'
    duration = len(audio)/16000
    lines = [traditional(line.strip()) for line in reference.splitlines() if line.strip()]
    if qwen or sensevoice:
        rows = qwen_rows(audio, model_path, lines, hotwords, sensevoice=sensevoice)
    else:
        initial_prompt = None if alvanlii else prompt
        if hotwords:
            keywords = '詞語：' + '、'.join(hotwords)
            initial_prompt = (initial_prompt + keywords) if initial_prompt else keywords
        data = mlx_whisper.transcribe(audio, path_or_hf_repo=str(model_path), language=language,
                                     word_timestamps=True, condition_on_previous_text=True,
                                     initial_prompt=initial_prompt, verbose=None)
        words = list(units(data['segments']))
        rows = align(audio, lines, words, model_path, language) if lines else segment_words(words, duration, fit_vertical=alvanlii)
    if not rows:
        raise ValueError('這段音訊沒有產生可用字幕')
    if sensevoice:
        for row in rows:
            if any(word.get('review') for word in row['words']):
                row['review'] = True
    if time_range is not None:
        for row in rows:
            for item in [row, *row['words']]:
                item['start'] = round(item['start']+offset, 3)
                item['end'] = round(item['end']+offset, 3)
    result = dict(duration=full_duration, mode='speech', model='qwen' if qwen else 'sensevoice' if sensevoice else 'alvanlii' if alvanlii else 'default', cues=rows)
    result['hotwords'] = hotwords
    if qwen or sensevoice:
        result['timing_source'] = 'Qwen3-ForcedAligner-0.6B'
        for row in rows:
            row['timing_source'] = result['timing_source']
    if time_range is not None:
        result['range'] = {'start': time_range[0], 'end': time_range[1]}
    return result


def stamp(ms):
    sec, millis = divmod(ms, 1000)
    minutes, seconds = divmod(sec, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}'


def wrap(text, limit=32):
    words = text.split()
    if len(' '.join(words)) <= limit or len(words)<2:
        return [' '.join(words)]
    cuts = [(' '.join(words[:i]), ' '.join(words[i:])) for i in range(1,len(words))]
    return list(min(cuts, key=lambda pair: max(map(len,pair))))


def validate(rows, duration):
    last = 0
    for i, row in enumerate(rows, 1):
        start, end = float(row['start']), float(row['end'])
        if (not math.isfinite(start) or not math.isfinite(end) or
                not last <= round(start*1000) < round(end*1000) <= round(duration*1000)):
            raise ValueError(f'第 {i} 句時間無效或與上一句重疊')
        if not row['text'].strip():
            raise ValueError(f'第 {i} 句缺少繁體文字')
        last = round(end*1000)


def export(project, fmt='srt', anchor=True):
    rows = project['cues']
    if not rows:
        raise ValueError('沒有可匯出的字幕')
    validate(rows, float(project['duration']))
    if fmt == 'txt':
        return '\n\n'.join(f"{r['text'].strip()}\n{r['jyutping'].strip()}" for r in rows)+'\n'
    content = []
    def block(start, end, body):
        content.append(f'{len(content)+1}\n{stamp(start)} --> {stamp(end)}\n'+ '\n'.join(body))
    first = round(float(rows[0]['start'])*1000)
    if anchor and first > 1:
        block(0, first-1, ['\u200b'])
    for row in rows:
        roman = wrap(row['jyutping'])
        if max(map(len, roman)) > 37:
            raise ValueError(f"第 {len(content)+1-int(anchor and first>1)} 句粵拼偏長，請拆句後匯出")
        block(round(float(row['start'])*1000), round(float(row['end'])*1000),
              [' '.join(row['text'].split()), *[line for line in roman if line]])
    return '\n\n'.join(content)+'\n'


def export_custom(project, fmt, fields, anchor=True):
    """Export selected layers in the requested order using sentence timing."""
    allowed = {'text', 'jyutping', 'translation', 'vocabulary'}
    if fmt not in ('srt', 'txt') or not isinstance(fields, list) or not fields or any(f not in allowed for f in fields) or len(fields) != len(set(fields)):
        raise ValueError('请选择有效的导出格式和内容')
    rows = project['cues']
    if not rows:
        raise ValueError('没有可导出的字幕')
    validate(rows, float(project['duration']))
    output = []
    for i, row in enumerate(rows, 1):
        body = []
        for field in fields:
            if field == 'text':
                body.append(' '.join(row['text'].split()))
            elif field == 'translation':
                value = ' '.join((row.get('translation') or '').split())
                if not value:
                    raise ValueError(f'请先填写第 {i} 句简体翻译')
                body.append(value)
            elif field == 'jyutping':
                value = row.get('jyutping') or ''
                if not value.strip():
                    raise ValueError(f'请先填写第 {i} 句粤拼')
                lines = wrap(value)
                if fmt == 'srt' and max(map(len, lines)) > 37:
                    raise ValueError(f'第 {i} 句粤拼偏长，请拆句后导出')
                body.extend(lines if fmt == 'srt' else [' '.join(value.split())])
            else:
                for term in row.get('vocabulary') or []:
                    word = ' '.join((term.get('word') or '').split())
                    meaning = ' '.join((term.get('meaning') or '').split())
                    jyutping = ' '.join((term.get('jyutping') or '').split())
                    if not word or not meaning:
                        raise ValueError(f'请填写第 {i} 句重点词和释义，或删除空词条')
                    body.extend([word + ('  ' + jyutping if jyutping else ''), meaning])
        if body:
            output.append((round(float(row['start'])*1000), round(float(row['end'])*1000), body))
    if not output:
        raise ValueError('没有重点词可导出，请先添加重点词')
    if fmt == 'txt':
        return '\n\n'.join('\n'.join(body) for _, _, body in output) + '\n'
    blocks = []
    def block(start, end, body):
        blocks.append(f'{len(blocks)+1}\n{stamp(start)} --> {stamp(end)}\n' + '\n'.join(body))
    first = output[0][0]
    if anchor and first > 1:
        block(0, first-1, ['\u200b'])
    for start, end, body in output:
        block(start, end, body)
    return '\n\n'.join(blocks) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('transcribe', help='生成可编辑的 JSON 项目')
    run.add_argument('audio', type=Path)
    run.add_argument('--model', default='auto',
                     help='auto（千问）、qwen、sensevoice、alvanlii、default（原 Whisper）或本地路径')
    run.add_argument('--reference', type=Path, help='UTF-8 讲稿或歌词，每行一句')
    run.add_argument('--hotwords', type=Path, help='UTF-8 热词文件，每行一个词')
    run.add_argument('-o', '--output', type=Path, required=True)
    out = commands.add_parser('export', help='从核稿项目导出')
    out.add_argument('project', type=Path)
    out.add_argument('-o', '--output', type=Path, required=True)
    out.add_argument('--no-anchor', action='store_true')
    commands.add_parser('web', help='启动本地核稿网页')
    args = parser.parse_args()
    try:
        if args.command=='web':
            from server import serve
            serve()
        elif args.command=='transcribe':
            reference=args.reference.read_text(encoding='utf-8-sig') if args.reference else ''
            model_path = resolve_model(args.model)
            hotwords = args.hotwords.read_text(encoding='utf-8-sig').splitlines() if args.hotwords else []
            data = transcribe(args.audio, model_path, reference, hotwords=hotwords)
            args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        else:
            fmt=args.output.suffix.lower().lstrip('.')
            if fmt not in ('srt','txt'):
                raise ValueError('请选择 .srt 或 .txt 输出文件')
            data=json.loads(args.project.read_text(encoding='utf-8-sig'))
            args.output.write_text(export(data,fmt,not args.no_anchor),encoding='utf-8')
    except (ValueError, OSError, ImportError) as e:
        parser.exit(1,f'{e}\n')


if __name__=='__main__':
    main()
