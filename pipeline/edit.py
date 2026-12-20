import argparse
import difflib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import transcribe as t
from pydantic import BaseModel, ValidationError

EDITED = Path("~/Downloads/Podcast-edited").expanduser()
FRAME = 0.01
CROSSFADE = 0.012
PAUSE_LIMIT = 0.8
PAUSE_KEEP = 0.5
SNAP = 0.08
HEAD_PAD = 0.3
TAIL_PAD = 0.8
JOIN_GAP = 0.3
LEAD = 0.12
TRAIL_SILENCE = 0.1
MIN_TRIM = 0.15
SECONDS_PER_CHAR = 0.35
MIN_SECONDS_PER_CHAR = 0.16
ALIGN_PAD = 0.5


class Cut(BaseModel):
    start: float
    end: float
    reason: Literal["head", "tail", "trim", "pause"]
    text: str = ""


class TrimmedLine(BaseModel):
    id: int
    keep: str


class TrimReply(BaseModel):
    lines: list[TrimmedLine]


TRIM_PROMPT = """你是 Podcast「八百屋 Boys」的剪輯師。主持人是 Kalan 與 Mooly，兩位在日本工作的台灣軟體工程師。本集主題：{title}。

以下是語音辨識的逐字稿片段，每行格式為「id<TAB>文字」，文字裡的「|」分隔辨識出的詞。這是第 {part} 段，共 {parts} 段。請刪掉以下四種內容，讓節目更緊湊，其他一律保留：
1. 開場前與結尾後：節目從「大家好」「歡迎收聽」這類開場開始，到「拜拜」「下次見」結束。開場前的閒聊與「我好了」「可以了」「那就開始吧」「有在錄嗎」這類錄音提示整行刪除
2. 口吃與重講：連續重複的詞（「對對對對」留一個「對」）、說到一半放棄重講的句子，只留最後完整的版本
3. 贅詞：句首或句中多餘的「然後」「就是」「那個」「嗯」「呃」。連續出現時只留一個或全刪，句子需要它們才通順時保留
4. 冗長句：整句重複前面已經講過的意思、或講到一半沒有下文且沒有資訊的句子
不要刪除單獨的內容詞（例如「可能」「其實」「也」「你」「一個」「比如說」），不要刪除總結、結論、笑點或回應對方的話。拿不準就保留。只能刪除整個詞，不能改字、加字、調換順序或合併行

每個 id 都要輸出，"keep" 是保留下來的詞，用「|」分隔，整行刪除就輸出空字串。只輸出 JSON，格式：{{"lines": [{{"id": 0, "keep": "..."}}]}}

{lines}"""


def tokens(words: list[dict]) -> list[str]:
    return [w["text"].strip() for w in words]


def kept_mask(words: list[dict], keep: str) -> list[bool] | None:
    original = tokens(words)
    kept = [k.strip() for k in keep.split("|") if k.strip()]
    matcher = difflib.SequenceMatcher(None, original, kept, autojunk=False)
    blocks = matcher.get_matching_blocks()
    if sum(b.size for b in blocks) != len(kept):
        return None
    mask = [False] * len(original)
    for block in blocks:
        for i in range(block.a, block.a + block.size):
            mask[i] = True
    return mask


def trim(title: str, segments: list[list[dict]]) -> list[list[bool]]:
    size = 60
    chunks = [(offset, segments[offset : offset + size]) for offset in range(0, len(segments), size)]

    def ask(offset: int, chunk: list[list[dict]]) -> list[list[bool]]:
        body = "\n".join(f"{offset + i}\t{'|'.join(tokens(words))}" for i, words in enumerate(chunk))
        prompt = TRIM_PROMPT.format(title=title, part=offset // size + 1, parts=len(chunks), lines=body)
        for _ in range(3):
            try:
                reply = TrimReply.model_validate(t.ask_claude(prompt)).lines
            except ValidationError:
                continue
            if [line.id for line in reply] != list(range(offset, offset + len(chunk))):
                continue
            masks = [kept_mask(words, line.keep) for words, line in zip(chunk, reply)]
            rejected = sum(m is None for m in masks)
            if rejected:
                print(f"  trim chunk {offset}: {rejected} lines were not pure deletions, kept whole", file=sys.stderr)
            return [m if m is not None else [True] * len(words) for m, words in zip(masks, chunk)]
        raise RuntimeError(f"trim chunk {offset} failed")

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [mask for masks in pool.map(lambda args: ask(*args), chunks) for mask in masks]


def romanize(text: str) -> str:
    from pypinyin import lazy_pinyin

    letters = "".join(lazy_pinyin(text)).lower()
    return "".join(c for c in letters if "a" <= c <= "z") or "*"


def align(audio: np.ndarray, segments: list[list[dict]], device: str) -> list[list[dict]]:
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=True).eval().to(device)
    tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()
    duration = len(audio) / t.SAMPLE_RATE
    aligned, failed, floor = [], 0, 0.0
    for words in segments:
        lo = max(floor, words[0]["start"] - ALIGN_PAD)
        hi = min(duration, words[-1]["end"] + ALIGN_PAD)
        clip = torch.from_numpy(audio[int(lo * t.SAMPLE_RATE) : int(hi * t.SAMPLE_RATE)].copy())[None].to(device)
        try:
            with torch.inference_mode():
                emission, _ = model(clip)
            spans = aligner(emission[0].cpu(), tokenizer([romanize(w["text"]) for w in words]))
        except RuntimeError:
            failed += 1
            aligned.append(words)
            floor = max(floor, words[-1]["end"])
            continue
        seconds = (hi - lo) / emission.shape[1]
        aligned.append(
            [
                {**w, "start": round(lo + span[0].start * seconds, 3), "end": round(lo + span[-1].end * seconds, 3)}
                for w, span in zip(words, spans)
            ]
        )
        floor = aligned[-1][-1]["end"]
    del model
    torch.cuda.empty_cache()
    print(f"  aligned {len(segments) - failed} of {len(segments)} segments", file=sys.stderr)
    return aligned


def loudness(audio: np.ndarray) -> np.ndarray:
    hop = int(FRAME * t.SAMPLE_RATE)
    frames = audio[: len(audio) // hop * hop].reshape(-1, hop)
    return 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)


def silence(db: np.ndarray) -> np.ndarray:
    floor, voice = np.percentile(db, 10), np.percentile(db, 90)
    return db < floor + 0.25 * (voice - floor)


def quietest(db: np.ndarray, lo: float, hi: float) -> float:
    a = min(max(0, int(lo / FRAME)), len(db) - 1)
    b = min(max(int(hi / FRAME), a + 1), len(db))
    return (a + int(np.argmin(db[a:b]))) * FRAME + FRAME / 2


def before_onset(db: np.ndarray, onset: float, earliest: float) -> float:
    return quietest(db, max(earliest, onset - LEAD), onset + FRAME)


def voice_ends(silent: np.ndarray, after: float, limit: float) -> float:
    run = int(TRAIL_SILENCE / FRAME)
    for frame in range(int(after / FRAME), int(limit / FRAME) - run):
        if silent[frame : frame + run].all():
            return frame * FRAME + FRAME
    return limit


def chars(text: str) -> int:
    return len(text.replace(" ", ""))


def voiced_between(silent: np.ndarray, after: float, before: float) -> bool:
    quiet_from = voice_ends(silent, after, before)
    return not silent[int(quiet_from / FRAME) : int(before / FRAME)].all()


def deleted_runs(words: list[dict], kept: list[bool], silent: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for i, keep in enumerate(kept):
        if keep:
            continue
        previous = words[i - 1] if i else None
        contiguous = runs and runs[-1][1] == i - 1
        close = contiguous and words[i]["start"] - previous["start"] < 0.6 + SECONDS_PER_CHAR * chars(previous["text"])
        if close and not voiced_between(silent, previous["end"], words[i]["start"] - LEAD):
            runs[-1] = (runs[-1][0], i)
        else:
            runs.append((i, i))
    return runs


def speech_cuts(words: list[dict], kept: list[bool], db: np.ndarray, duration: float) -> list[Cut]:
    silent = silence(db)
    kept_words = [w for w, k in zip(words, kept) if k]
    cuts = [
        Cut(start=0, end=max(0, kept_words[0]["start"] - HEAD_PAD), reason="head"),
        Cut(
            start=min(duration, voice_ends(silent, kept_words[-1]["end"], duration) + TAIL_PAD),
            end=duration,
            reason="tail",
        ),
    ]
    for i, j in deleted_runs(words, kept, silent):
        text = "".join(w["text"] for w in words[i : j + 1]).strip()
        next_onset = words[j + 1]["start"] if j + 1 < len(words) else duration
        previous = words[i - 1] if i else None
        earliest = previous["start"] + MIN_SECONDS_PER_CHAR * chars(previous["text"]) if previous else 0
        start = before_onset(db, max(words[i]["start"], earliest), earliest)
        ended = voice_ends(silent, words[j]["end"], next_onset)
        if next_onset - ended < JOIN_GAP:
            end = before_onset(db, next_onset, max(start, words[j]["start"] + 0.05))
        else:
            end = ended + FRAME
        longest = 0.5 + SECONDS_PER_CHAR * chars(text)
        if end - start > longest:
            end = quietest(db, words[j]["end"], min(next_onset, words[j]["end"] + 3 * SNAP))
        if start < end <= start + longest and end - start >= MIN_TRIM:
            cuts.append(Cut(start=round(start, 3), end=round(end, 3), reason="trim", text=text))
    return cuts


def pause_cuts(db: np.ndarray, speech: list[Cut], kept_words: list[dict]) -> list[Cut]:
    removed = np.zeros(len(db), dtype=bool)
    for cut in speech:
        removed[int(cut.start / FRAME) : int(cut.end / FRAME) + 1] = True
    remaining = np.flatnonzero(~removed)
    silent = silence(db)
    for word in kept_words:
        silent[max(0, int(word["start"] / FRAME) - 5) : int(word["end"] / FRAME) + 30] = False
    silent = silent[remaining]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], silent.astype(np.int8), [0]])))
    margin = int(PAUSE_KEEP / 2 / FRAME)
    cuts = []
    for a, b in zip(edges[::2], edges[1::2]):
        if (b - a) * FRAME <= PAUSE_LIMIT:
            continue
        frames = remaining[a + margin : b - margin]
        for run in np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1):
            cuts.append(Cut(start=round(run[0] * FRAME, 3), end=round((run[-1] + 1) * FRAME, 3), reason="pause"))
    return cuts


def merge(cuts: list[Cut]) -> list[Cut]:
    merged: list[Cut] = []
    for cut in sorted((c for c in cuts if c.end - c.start > 2 * CROSSFADE), key=lambda c: c.start):
        if merged and cut.start <= merged[-1].end + 2 * CROSSFADE:
            last = merged[-1]
            reasons = [last.reason, cut.reason]
            last.end = max(last.end, cut.end)
            last.reason = next(r for r in ("head", "tail", "trim", "pause") if r in reasons)
            last.text = " ".join(x for x in (last.text, cut.text) if x)
        else:
            merged.append(cut.model_copy())
    return merged


def kept_spans(cuts: list[Cut], duration: float) -> list[tuple[float, float]]:
    spans, cursor = [], 0.0
    for start, end in [(c.start, c.end) for c in cuts] + [(duration, duration)]:
        if start - cursor >= 2 * CROSSFADE + FRAME:
            spans.append((cursor, start))
        cursor = max(cursor, end)
    return spans


def render(source: Path, spans: list[tuple[float, float]], target: Path) -> None:
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    fade = int(CROSSFADE * rate)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    pieces: list[np.ndarray] = []
    for start, end in spans:
        piece = audio[int(start * rate) : int(end * rate)].copy()
        if len(piece) < 2 * fade:
            continue
        if pieces:
            tail = pieces[-1][-fade:]
            pieces[-1] = pieces[-1][:-fade]
            piece[:fade] = tail * (1 - ramp) + piece[:fade] * ramp
        pieces.append(piece)
    out = np.concatenate(pieces)
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    temporary = target.with_suffix(".part.wav")
    sf.write(temporary, out, rate, subtype="PCM_24")
    temporary.rename(target)


def joints(spans: list[tuple[float, float]]) -> list[float]:
    lengths = np.array([e - s for s, e in spans])
    return list(np.cumsum(lengths - CROSSFADE)[:-1])


def check(expected: str, edited_asr: list[list[dict]], joints: list[float]) -> dict:
    words = [w for segment in edited_asr for w in segment]
    actual = "".join(w["text"].strip() for w in words)
    times = [w["start"] for w in words for _ in w["text"].strip()]
    matcher = difflib.SequenceMatcher(None, expected, actual, autojunk=False)
    joint_times = np.array(joints)
    near, far = 0, 0
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        moment = times[min(b1, len(times) - 1)]
        errors = max(a2 - a1, b2 - b1)
        if len(joint_times) and np.abs(joint_times - moment).min() < 0.5:
            near += errors
        else:
            far += errors
    near_seconds = min(len(joints) * 1.0, words[-1]["end"])
    far_seconds = max(1.0, words[-1]["end"] - near_seconds)
    return {
        "char_error_rate": round((near + far) / max(1, len(expected)), 4),
        "errors_per_second_near_joints": round(near / max(1.0, near_seconds), 4),
        "errors_per_second_elsewhere": round(far / far_seconds, 4),
        "joints": len(joints),
    }


def recording(path: Path) -> t.Episode:
    match = re.search(r"(rec\d+)-(.+)$", path.stem)
    if not match:
        raise SystemExit(f"{path.name}: expected a name like 未發布-rec24-退休.wav")
    return t.Episode(key=match.group(1), number=None, title=match.group(2), source=str(EDITED / path.name), notes="")


@dataclass
class Plan:
    episode: t.Episode
    duration: float
    expected: str
    cuts: list[Cut]
    spans: list[tuple[float, float]]

    @property
    def edited_duration(self) -> float:
        return sum(e - s for s, e in self.spans) - CROSSFADE * (len(self.spans) - 1)

    @property
    def removed(self) -> dict[str, float]:
        return {
            r: round(sum(c.end - c.start for c in self.cuts if c.reason == r), 1)
            for r in ("head", "tail", "trim", "pause")
        }


def make_plan(path: Path, device: str) -> Plan:
    episode = recording(path)
    key = episode.key
    raw = t.decode(path)
    duration = len(raw) / t.SAMPLE_RATE
    segments = t.cached(t.CACHE / "asr" / f"{key}-raw.json", lambda: t.transcribe(raw, device))
    masks = t.cached(t.CACHE / "trim" / f"{key}.json", lambda: trim(episode.title, segments))
    aligned = t.cached(t.CACHE / "align" / f"{key}.json", lambda: align(raw, segments, device))
    words = [w for segment in aligned for w in segment]
    kept = [k for mask in masks for k in mask]
    kept_words = [w for w, k in zip(words, kept) if k]
    db = loudness(raw)
    speech = merge(speech_cuts(words, kept, db, duration))
    cuts = merge(speech + pause_cuts(db, speech, kept_words))
    expected = "".join(w["text"].strip() for w in kept_words)
    return Plan(episode, duration, expected, cuts, kept_spans(cuts, duration))


def write_report(path: Path, plan: Plan) -> None:
    EDITED.mkdir(parents=True, exist_ok=True)
    (EDITED / f"{path.stem}.cuts.tsv").write_text(
        "start\tend\tseconds\treason\ttext\n"
        + "".join(f"{c.start:.2f}\t{c.end:.2f}\t{c.end - c.start:.2f}\t{c.reason}\t{c.text}\n" for c in plan.cuts),
        encoding="utf-8",
    )


def edit(path: Path, device: str, plan_only: bool) -> t.Episode | None:
    plan = make_plan(path, device)
    episode, key = plan.episode, plan.episode.key
    print(
        f"{key} {episode.title}: {plan.duration / 60:.1f} min -> {plan.edited_duration / 60:.1f} min, removed {plan.removed}",
        file=sys.stderr,
    )
    write_report(path, plan)
    if plan_only:
        return None
    target = Path(episode.source)
    stored = t.CACHE / "plan" / f"{key}.json"
    current = json.dumps([c.model_dump() for c in plan.cuts], ensure_ascii=False)
    if not stored.exists() or stored.read_text(encoding="utf-8") != current or not target.exists():
        for stale in [t.CACHE / stage / f"{key}.json" for stage in ("asr", "speakers", "corrected", "summary")]:
            stale.unlink(missing_ok=True)
        render(path, plan.spans, target)
        stored.parent.mkdir(exist_ok=True)
        stored.write_text(current, encoding="utf-8")

    t.process(episode, device)
    edited_asr = json.loads((t.CACHE / "asr" / f"{key}.json").read_text(encoding="utf-8"))
    quality = check(plan.expected, edited_asr, joints(plan.spans))
    print(f"  check {quality}", file=sys.stderr)
    (t.CACHE / "check").mkdir(exist_ok=True)
    (t.CACHE / "check" / f"{key}.json").write_text(
        json.dumps(
            {
                "minutes": [round(plan.duration / 60, 1), round(plan.edited_duration / 60, 1)],
                "removed": plan.removed,
                **quality,
            }
        ),
        encoding="utf-8",
    )
    return episode


def main():
    parser = argparse.ArgumentParser(description="Tighten unpublished 八百屋 Boys recordings and transcribe the result")
    parser.add_argument("wavs", nargs="+", type=Path, help="assembled recordings named like 未發布-rec24-退休.wav")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--plan-only", action="store_true", help="write the cut list without rendering or transcribing")
    args = parser.parse_args()

    done = []
    for path in args.wavs:
        try:
            if episode := edit(path, args.device, args.plan_only):
                done.append(episode)
        except Exception as error:
            print(f"{path.name} failed: {error!r}", file=sys.stderr)

    if not done:
        return
    published = [p.stem for p in (t.CACHE / "summary").glob("*.json") if p.stem.isdigit()]
    names = t.name_speakers(sorted(published, key=int) + [e.key for e in done])
    for episode in done:
        corrected = json.loads((t.CACHE / "corrected" / f"{episode.key}.json").read_text(encoding="utf-8"))
        summary = json.loads((t.CACHE / "summary" / f"{episode.key}.json").read_text(encoding="utf-8"))
        print(f"{episode.key}: wrote {t.export(episode, corrected, summary, names[episode.key])}", file=sys.stderr)


if __name__ == "__main__":
    main()
