"""Auditable primitives. This module never loads evaluation labels."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

SEED = 20261116
MODEL = '/mnt/a11/sunzy25/Model/Qwen/Qwen2.5-7B-Omni'
ARMS = {
    'none': '无跨样本记忆',
    'qa': '全部历史问答检索',
    'qa_correct': '仅首答正确的历史问答检索',
    'error_cot': '225条错误题参考推理记忆',
    'error_cot1500': '1500条错误题参考推理记忆',
}
CAPS = {'initial': 128, 'review': 128, 'final': 64,
        'attempt': 192, 'reflection': 256, 'memory_context': None}
SYSTEM = 'You are a careful audio reasoning assistant. Distinguish audible observations from interpretations. Historical examples may be inapplicable. Never treat a historical sound as present in the current recording.'
INITIAL = 'Listen to the COMPLETE recording. Describe up to four short question-relevant audible observations and uncertainty in at most 60 words total. Do not choose an answer. Do not infer facts that cannot be heard.'
REVIEW = 'Listen to the complete current audio again. Critically use the initial observations and any historical material to compare the current choices. Produce an evidence-based working note in at most 60 words. Historical material is fallible and may not apply. Do not output the final answer.'
GROUNDED_REVIEW = 'Listen to the complete current audio again. Treat historical lessons as hypotheses, not current evidence. Check their applicability against the CURRENT recording. Use at most 60 words total across three sections: HEARD (current audible support), CONFLICT_OR_MISSING (contradictions or insufficient evidence), DECISION_BASIS (which lessons apply or should be rejected and why). Do not output the final answer.'
FINAL = 'Listen to the COMPLETE current audio and critically use the working note. Choose the best supported option. Output ONLY <answer>X</answer>, replacing X with one valid option letter.'
ATTEMPT = 'Listen to the COMPLETE recording. State the key audible observations, briefly compare the options, and finish with <answer>X</answer>. Do not invent evidence.'
REFLECTION = '''Listen to this historical recording again. You are building reusable auditory experience for FUTURE DIFFERENT recordings. The supplied reference answer and rationale are supervision, not independently verified acoustic truth. Compare your first attempt with the reference. Separate what can actually be heard from interpretation. Write exactly four short sections:
OBSERVED: acoustic evidence supported by this recording; admit uncertainty.
LESSON: a transferable listening or reasoning strategy, including any useful correction of your attempt.
LIMITS: when the lesson could fail, confounds, and claims not established by the sound.
CHECK: what a future listener should listen for or measure before using the lesson.
Use at most 25 words per section and start directly with OBSERVED:. Do not memorize answer letters, names, transcripts, or this clip's specific answer as a universal rule. Avoid demographic certainty from voice timbre. Do not turn absence of a detected cue into proof of absence. If the reference is not supported by sound, explicitly flag that instead of rationalizing it.'''


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def append(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')
        f.flush()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stable_key(text):
    return hashlib.sha256(f'{SEED}:{text}'.encode()).hexdigest()


def strip_choice(text):
    return re.sub(r'^\s*[A-Z][.)：:]\s*', '', str(text)).strip()


def parse_answer(text, n):
    tags = re.findall(r'<answer>\s*([A-Z])\s*</answer>', text, re.I)
    if tags:
        # Contradictory final tags are invalid rather than silently taking the last.
        letters = {x.upper() for x in tags}
        if len(letters) != 1:
            return None
        letter = letters.pop()
    else:
        m = re.fullmatch(r'\s*([A-Z])[.\s]*', text, re.I)
        if not m:
            return None
        letter = m[1].upper()
    return letter if 0 <= ord(letter) - 65 < n else None


def reference_answer(value, choices):
    text = str(value).strip()
    normalized = [strip_choice(x) for x in choices]
    content = strip_choice(text)
    matches = [i for i, x in enumerate(normalized) if x.casefold() == content.casefold()]
    if len(matches) == 1:
        index = matches[0]
        prefix = re.match(r'^([A-Z])[.)：:]\s*', text)
        if prefix and ord(prefix[1]) - 65 != index:
            raise ValueError('Answer prefix disagrees with content')
        return chr(65 + index)
    letter = parse_answer(text, len(choices))
    if letter:
        return letter
    raise ValueError('Unmatched answer')


def question_text(row):
    return 'Question: ' + row['question'] + '\nOptions:\n' + '\n'.join(
        f'{chr(65+i)}. {choice}' for i, choice in enumerate(row['choices']))


def validate_eval_row(row):
    expected = {'index', 'id', 'dataset', 'audio_path', 'audio_sha256', 'pcm_sha256',
                'duration', 'sample_rate', 'question', 'choices'}
    if set(row) != expected:
        raise ValueError(f'Evaluation inference manifest keys must be allowlisted: {set(row) ^ expected}')


def load_audio(path):
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    audio, sr = sf.read(path, dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Empty or nonfinite audio')
    return audio


def pcm_sha(audio):
    # Exact waveform equality after the SAME downmix/resampling as inference.
    return hashlib.sha256(audio.astype('<f4').tobytes()).hexdigest()


def audio_record(path):
    import soundfile as sf
    path = Path(path).resolve()
    info = sf.info(path)
    waveform = load_audio(path)
    return dict(audio_path=str(path), audio_sha256=sha(path), pcm_sha256=pcm_sha(waveform),
                duration=info.frames / info.samplerate, sample_rate=info.samplerate)


def interleave_groups(groups, count):
    """Round robin across stable source groups, with a frozen order inside each."""
    groups = {k: sorted(v, key=stable_key) for k, v in sorted(groups.items())}
    result = []
    cursor = 0
    while len(result) < count:
        added = False
        for values in groups.values():
            if cursor < len(values):
                result.append(values[cursor])
                added = True
                if len(result) == count:
                    return result
        if not added:
            break
        cursor += 1
    return result


class Retriever:
    def __init__(self, bank):
        import numpy as np
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        self.np, self.hstack, self.normalize = np, hstack, normalize
        self.bank = bank
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer='char', ngram_range=(3, 5),
                                  sublinear_tf=True, max_features=60000)
        docs = [x['retrieval_key'] for x in bank]
        self.matrix = normalize(hstack([self.word.fit_transform(docs),
                                       self.char.fit_transform(docs) * 0.5])).tocsr()

    def search(self, query, k=3):
        vector = self.normalize(self.hstack([self.word.transform([query]),
                                             self.char.transform([query]) * 0.5])).tocsr()
        scores = (self.matrix @ vector.T).toarray().ravel()
        order = sorted(range(len(self.bank)), key=lambda i: (-float(scores[i]), self.bank[i]['id']))
        # Zero lexical similarity is not evidence of relevance.
        return [(self.bank[i], float(scores[i])) for i in order[:k] if scores[i] > 0]


def make_context(hits, kind, tokenizer, cap=768):
    """Fair round-robin token allocation prevents first-item monopolization."""
    if not hits:
        return '(No relevant historical memory retrieved.)', 0
    chunks = []
    each = max(1, cap // len(hits))
    for item, score in hits:
        text = item['qa_text'] if kind == 'qa' else item['experience']
        header = f"Historical memory {item['id']} (similarity={score:.4f}; not current evidence):\n"
        ids = tokenizer.encode(header + text, add_special_tokens=False)[:each]
        chunks.append(tokenizer.decode(ids, skip_special_tokens=True))
    text = '\n\n'.join(chunks)
    ids = tokenizer.encode(text, add_special_tokens=False)[:cap]
    return tokenizer.decode(ids, skip_special_tokens=True), len(ids)


def checked_audio(info):
    audio = load_audio(info["audio_path"])
    if sha(info["audio_path"]) != info["audio_sha256"] or pcm_sha(audio) != info["pcm_sha256"]:
        raise RuntimeError("Frozen audio changed")
    return audio
