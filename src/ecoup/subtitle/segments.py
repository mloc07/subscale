"""Subtitle segment data types and normalisation (merge / split / timing rules)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from .config import SegmentConfig


@dataclass
class WordTiming:
    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    language: Optional[str] = None
    words: Optional[list[WordTiming]] = None


@dataclass
class TranslatedSegment:
    start: float
    end: float
    source: str
    text: str                      # translated text (equals ``source`` if translation failed)
    language: Optional[str] = None
    failed: bool = False           # True: translation blocked/failed, original text kept
    note: str = ""


_SENTENCE_END = re.compile(r"(?<=[\.\!\?。！？…])\s*")
_CLAUSE_END = re.compile(r"(?<=[,;:、，；：])\s*")
_SENTENCE_CHAR = set(".!?。！？…")
_CLAUSE_CHAR = set(",;:、，；：")
_PUNCT_NO_LEADING_SPACE = set(",.!?;:)]}。！？、，；：…'’”\"")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_CJK_TRAILING_PARTICLES = set("了的啊呀呢吗吧哦嘛着过么咯啦哈")


def _join_word_tokens(words: list[WordTiming]) -> str:
    """Join word tokens cleanly, preserving native Whisper spacing and adding spaces for bare non-CJK tokens."""
    if not words:
        return ""
    parts: list[str] = []
    for w in words:
        tok = w.word or ""
        if not tok.strip():
            continue
        if not parts:
            parts.append(tok.lstrip())
            continue
        prev = parts[-1]
        has_gap_ws = prev[-1].isspace() or tok[0].isspace()
        if has_gap_ws or tok[0] in _PUNCT_NO_LEADING_SPACE or prev.endswith(("(", "[", "{", "'", "’", "\"", "“")):
            parts.append(tok)
        elif _CJK.match(prev[-1]) and _CJK.match(tok[0]):
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts)


def _sanitize_words(words: list[WordTiming], cfg: SegmentConfig) -> list[WordTiming]:
    """Sort words, fix inverted bounds, and clamp anomalous single-word DTW silence spans."""
    cleaned = [
        WordTiming(
            start=float(w.start),
            end=max(float(w.start) + 0.05, float(w.end)),
            word=w.word,
            probability=float(getattr(w, "probability", 1.0)),
        )
        for w in words
        if (w.word or "").strip()
    ]
    if not cleaned:
        return []
    cleaned.sort(key=lambda w: (w.start, w.end))

    n = len(cleaned)
    out: list[WordTiming] = []
    for i, w in enumerate(cleaned):
        start, end = w.start, w.end
        prev_end = out[-1].end if out else 0.0
        if start < prev_end:
            start = prev_end
            if end <= start:
                end = start + 0.05

        tok = w.word.strip()
        cjk = _is_cjk(tok)
        if cjk and len(tok) >= 3:
            word_max = max(cfg.max_word_duration, min(cfg.max_duration, len(tok) * 0.45))
        elif not cjk and len(tok) >= 12:
            word_max = max(cfg.max_word_duration, min(cfg.max_duration, len(tok) * 0.16))
        else:
            word_max = cfg.max_word_duration

        dur = end - start
        if dur > word_max:
            # Whisper DTW occasionally attaches a long silence tail/head to a single word.
            per_char = 0.35 if cjk else 0.16
            min_est = 0.7 if i == 0 else 0.5
            est = min(word_max, max(min_est, len(tok) * per_char))
            glued_next = (i + 1 < n) and (cleaned[i + 1].start - end <= 0.35)
            glued_prev = (i > 0) and (start - prev_end <= 0.35)
            if glued_next and not glued_prev:
                start = max(prev_end, end - est)
            elif glued_prev and not glued_next:
                end = start + est
            elif i == 0 and n > 1:
                start = max(prev_end, end - est)
            else:
                end = start + est

        out.append(WordTiming(start=round(start, 3), end=round(end, 3), word=w.word, probability=w.probability))
    return out


def regroup_segment_by_words(seg: Segment, cfg: SegmentConfig) -> list[Segment]:
    """Split a segment using word-level timestamps at pauses, punctuation, and duration/char budgets."""
    if not seg.words:
        return split_segment(seg, cfg)
    words = _sanitize_words(seg.words, cfg)
    if not words:
        return split_segment(seg, cfg)

    char_budget = cfg.max_chars_per_line * cfg.max_lines
    chunks: list[Segment] = []
    buf: list[WordTiming] = []

    def _flush() -> None:
        if not buf:
            return
        txt = clean_text(_join_word_tokens(buf))
        if txt:
            chunks.append(
                Segment(
                    start=buf[0].start,
                    end=max(buf[0].start + 0.05, buf[-1].end),
                    text=txt,
                    language=seg.language,
                )
            )
        buf.clear()

    for w in words:
        if buf:
            prev_w = buf[-1]
            prev_str = prev_w.word.strip()
            last_ch = prev_str[-1] if prev_str else ""
            gap = w.start - prev_w.end
            cur_dur = prev_w.end - buf[0].start
            cand_dur = w.end - buf[0].start
            cur_txt = clean_text(_join_word_tokens(buf))
            cand_txt = clean_text(_join_word_tokens(buf + [w]))

            pause_break = gap > cfg.max_word_gap
            sentence_break = (last_ch in _SENTENCE_CHAR) and (
                cur_dur >= cfg.min_duration or cand_dur > cfg.max_duration * 0.75 or len(cand_txt) > cfg.max_chars_per_line
            )
            clause_break = (last_ch in _CLAUSE_CHAR) and (
                cand_dur > cfg.max_duration * 0.75 or len(cur_txt) >= cfg.max_chars_per_line
            )
            budget_break = (cand_dur > cfg.max_duration) or (len(cand_txt) > char_budget)

            tok_str = w.word.strip()
            is_cjk_trailing_particle = bool(
                tok_str
                and (
                    (len(tok_str) == 1 and tok_str in _CJK_TRAILING_PARTICLES)
                    or (tok_str[0] in _CJK_TRAILING_PARTICLES and _is_cjk(prev_str))
                )
            )
            if (budget_break or clause_break) and not pause_break and is_cjk_trailing_particle:
                buf.append(w)
                _flush()
                continue

            if pause_break or sentence_break or clause_break or budget_break:
                _flush()
        buf.append(w)

    _flush()
    out: list[Segment] = []
    for c in chunks:
        out.extend(split_segment(c, cfg))
    return out


def _is_cjk(text: str) -> bool:
    return len(_CJK.findall(text)) > max(1, len(text) // 4)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def wrap_lines(text: str, max_chars: int, max_lines: int) -> str:
    """Greedy word wrap into at most ``max_lines`` lines (CJK wraps by character)."""
    text = clean_text(text)
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    cjk = _is_cjk(text)
    tokens = list(text) if cjk else text.split(" ")
    sep = "" if cjk else " "
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        cand = tok if not cur else cur + sep + tok
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        # Re-balance: give the overflow to the last line rather than dropping text.
        head, tail = lines[: max_lines - 1], lines[max_lines - 1:]
        lines = head + [sep.join(tail)]
    return "\n".join(lines)


def _split_text(text: str, parts: int) -> list[str]:
    """Split text into ``parts`` pieces preferring sentence/clause boundaries."""
    text = clean_text(text)
    if parts <= 1:
        return [text]
    pieces = [p for p in _SENTENCE_END.split(text) if p.strip()]
    if len(pieces) < parts:
        pieces = [p for piece in pieces for p in _CLAUSE_END.split(piece) if p.strip()]
    cjk = _is_cjk(text)
    if len(pieces) < parts:
        tokens = list(text) if cjk else text.split(" ")
        sep = "" if cjk else " "
        size = max(1, -(-len(tokens) // parts))
        pieces = [sep.join(tokens[i : i + size]) for i in range(0, len(tokens), size)]
    # Greedily pack pieces into ``parts`` groups of similar length.
    total = sum(len(p) for p in pieces)
    target = total / parts
    groups: list[list[str]] = [[]]
    acc = 0
    for p in pieces:
        if groups[-1] and acc + len(p) / 2 > target and len(groups) < parts:
            groups.append([])
            acc = 0
        groups[-1].append(p)
        acc += len(p)
    sep = "" if cjk else " "
    return [sep.join(g) for g in groups if g]


def split_segment(seg: Segment, cfg: SegmentConfig) -> list[Segment]:
    """Split segments that are too long (duration or characters-per-line budget)."""
    text = clean_text(seg.text)
    dur = max(0.0, seg.end - seg.start)
    char_budget = cfg.max_chars_per_line * cfg.max_lines
    parts = 1
    if dur > cfg.max_duration:
        parts = max(parts, int(-(-dur // cfg.max_duration)))
    if len(text) > char_budget:
        parts = max(parts, int(-(-len(text) // char_budget)))
    if parts <= 1:
        return [replace(seg, text=text)]
    chunks = _split_text(text, parts)
    if len(chunks) <= 1:
        return [replace(seg, text=text)]
    total_chars = sum(len(c) for c in chunks) or 1
    out: list[Segment] = []
    t = seg.start
    for i, c in enumerate(chunks):
        share = dur * len(c) / total_chars
        if share > cfg.max_duration and len(c) < 10:
            c_dur = min(share, max(cfg.min_duration, float(len(c)) * 1.5, 3.5))
            end = t + c_dur
            out.append(Segment(start=t, end=end, text=c, language=seg.language))
            t = t + share
        else:
            end = seg.end if i == len(chunks) - 1 else t + share
            out.append(Segment(start=t, end=end, text=c, language=seg.language))
            t = end
    return out


def normalize_segments(segments: list[Segment], cfg: SegmentConfig) -> list[Segment]:
    """Sort, regroup by word timestamps if present, drop empties, merge short, split long and remove overlaps."""
    expanded: list[Segment] = []
    for s in segments:
        if s.words:
            expanded.extend(regroup_segment_by_words(s, cfg))
        else:
            t = clean_text(s.text)
            if t:
                expanded.append(replace(s, text=t, words=None))

    items = [replace(s, text=clean_text(s.text), words=None) for s in expanded if clean_text(s.text)]
    items.sort(key=lambda s: (s.start, s.end))
    for s in items:  # guard against inverted/zero-length timing from the ASR
        if s.end <= s.start:
            s.end = s.start + cfg.min_duration

    merged: list[Segment] = []
    for s in items:
        if merged:
            prev = merged[-1]
            gap = s.start - prev.end
            prev_cjk = _is_cjk(prev.text)
            ends_sentence = bool(prev.text) and prev.text[-1] in _SENTENCE_CHAR
            tiny_orphan = (not ends_sentence) and (
                (len(prev.text) <= 3) if prev_cjk else (len(prev.text) <= 6)
            )
            short = ((prev.end - prev.start) < cfg.min_duration) or tiny_orphan
            if short and gap <= cfg.merge_gap:
                cjk = _is_cjk(prev.text + s.text)
                joiner = "" if cjk else " "
                cand = prev.text + joiner + s.text
                if (s.end - prev.start) <= cfg.max_duration and len(cand) <= cfg.max_chars_per_line * cfg.max_lines:
                    prev.text = cand
                    prev.end = max(prev.end, s.end)
                    continue
        merged.append(replace(s))

    out: list[Segment] = []
    for s in merged:
        out.extend(split_segment(s, cfg))

    # Enforce minimum duration & reading speed with a bounded tail extension into silence.
    for i, s in enumerate(out):
        nxt_start = out[i + 1].start if i + 1 < len(out) else float("inf")
        orig_end = s.end
        if s.end - s.start < cfg.min_duration:
            s.end = min(s.start + cfg.min_duration, nxt_start)
        if s.end > nxt_start:
            s.end = nxt_start
        need = len(s.text) / cfg.max_chars_per_second
        if s.end - s.start < need:
            tail_cap = min(
                nxt_start,
                s.start + cfg.max_duration,
                orig_end + cfg.max_tail_extend,
            )
            s.end = max(s.end, min(s.start + need, tail_cap))

    out = [s for s in out if s.end > s.start]
    if cfg.lead_in > 0:
        for i, s in enumerate(out):
            prev_end = out[i - 1].end if i > 0 else 0.0
            cand_start = max(prev_end, round(s.start - cfg.lead_in, 3))
            if cand_start < s.end - 0.05:
                s.start = cand_start
    return out


def snap_segments_to_speech_onset(
    segments: list[Segment],
    wav_path: str | Path,
    cfg: SegmentConfig,
) -> list[Segment]:
    """Pull late cue starts back to actual acoustic speech onset in *wav_path* (+ lead-in)."""
    if not segments or cfg.max_onset_snap <= 0:
        return segments

    try:
        import wave
        import numpy as np

        with wave.open(str(wav_path), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getnframes() == 0:
                return segments
            sr = wf.getframerate()
            nch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        if sr <= 0:
            return segments
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1:
            arr = arr[: (len(arr) // nch) * nch].reshape(-1, nch).mean(axis=1)
        hop = max(1, int(sr * 0.025))
        n_f = len(arr) // hop
        if n_f <= 0:
            return segments
        frame_sec = hop / float(sr)
        rms = np.sqrt(np.mean(arr[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
        noise_floor = float(np.percentile(rms, 25))
        thr = max(noise_floor * 2.5, 0.005)
    except Exception:
        return segments

    out: list[Segment] = []
    for s in segments:
        item = replace(s)
        prev_end = out[-1].end if out else 0.0
        f_s = min(n_f - 1, max(0, int(item.start / frame_sec)))
        f_lo = min(f_s, max(0, int(max(prev_end, item.start - cfg.max_onset_snap) / frame_sec)))
        look_start = max(f_lo, f_s - 4)
        act = np.where(rms[look_start : f_s + 1] > thr)[0]
        if len(act) > 0:
            cur = look_start + int(act[-1])
            while cur > f_lo:
                if rms[cur - 1] > thr:
                    cur -= 1
                elif cur - 2 >= f_lo and rms[cur - 2] > thr:
                    cur -= 2
                elif cur - 3 >= f_lo and rms[cur - 3] > thr:
                    cur -= 3
                else:
                    break
            onset_t = cur * frame_sec
            target_start = max(prev_end, round(onset_t - cfg.lead_in, 3))
            if target_start < item.start and target_start < item.end - 0.05:
                item.start = target_start
        out.append(item)
    return out
