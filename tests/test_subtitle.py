"""Unit tests for the subtitle module (no real API / model calls)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ecoup.subtitle.asr import AsrResult, _resolve_compute_type
from ecoup.subtitle.burn import escape_filter_value
from ecoup.subtitle.config import AsrConfig, BurnConfig, SegmentConfig, SubtitleConfig, TranslateConfig
from ecoup.subtitle.pipeline import SubtitlePipeline
from ecoup.subtitle.segments import Segment, TranslatedSegment, WordTiming, normalize_segments, regroup_segment_by_words, wrap_lines
from ecoup.subtitle.srt import build_ass, format_ts, parse_ts, read_srt, validate_timeline, write_srt
from ecoup.subtitle.translate.gemini import (
    BlockedError, CountMismatchError, GeminiTranslator, ModelNotFoundError, RetryableError, TranslationError,
)

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


# ----------------------------------------------------------------- segments
def test_normalize_empty_and_blank():
    assert normalize_segments([], SegmentConfig()) == []
    assert normalize_segments([Segment(0, 1, "   "), Segment(1, 2, "")], SegmentConfig()) == []


def test_normalize_merges_short_and_removes_overlap():
    cfg = SegmentConfig()
    segs = [Segment(0.0, 0.3, "Hi"), Segment(0.4, 2.0, "there friend"), Segment(1.9, 3.0, "overlap")]
    out = normalize_segments(segs, cfg)
    assert out[0].text == "Hi there friend"
    validate_timeline([(s.start, s.end) for s in out])


def test_normalize_splits_long_segment():
    cfg = SegmentConfig(max_duration=4.0)
    seg = Segment(0.0, 12.0, "One sentence here. Another sentence follows. A third one ends it.")
    out = normalize_segments([seg], cfg)
    assert len(out) >= 3
    assert out[0].start == 0.0 and abs(out[-1].end - 12.0) < 1e-6 or out[-1].end <= 12.0
    validate_timeline([(s.start, s.end) for s in out])


def test_normalize_fixes_inverted_timing():
    out = normalize_segments([Segment(5.0, 5.0, "zero length")], SegmentConfig())
    assert out and out[0].end > out[0].start


def test_wrap_lines_vietnamese_and_cjk():
    vi = wrap_lines("Xin chào các bạn, hôm nay chúng ta sẽ học một bài rất thú vị và dài", 20, 2)
    assert vi.count("\n") <= 1 and "Xin chào" in vi
    cjk = wrap_lines("这是一个很长很长的中文字幕需要被自动换行处理才可以显示", 10, 2)
    assert cjk.count("\n") <= 1 and cjk.replace("\n", "").startswith("这是一个")


# --------------------------------------------------------------------- srt
def test_timestamp_roundtrip():
    for t in (0.0, 1.5, 59.999, 3661.25):
        assert abs(parse_ts(format_ts(t)) - t) < 1e-3


def test_srt_write_read_unicode(tmp_path):
    cues = [(0.0, 1.0, "Xin chào thế giới – dấu tiếng Việt"), (1.2, 2.0, "日本語\nline 2")]
    p = write_srt(tmp_path / "a.srt", cues)
    assert p.read_bytes().decode("utf-8")  # valid UTF-8
    back = read_srt(p)
    assert [c[2] for c in back] == [c[2] for c in cues]


def test_srt_rejects_overlap_and_inverted(tmp_path):
    with pytest.raises(ValueError):
        write_srt(tmp_path / "x.srt", [(0, 2, "a"), (1, 3, "b")])
    with pytest.raises(ValueError):
        write_srt(tmp_path / "y.srt", [(2, 1, "a")])


def test_srt_empty_cue_list(tmp_path):
    p = write_srt(tmp_path / "e.srt", [])
    assert read_srt(p) == []


def test_ass_scales_with_resolution_and_escapes():
    small = build_ass([(0, 1, "a\nb {x}")], 406, 720, BurnConfig())
    big = build_ass([(0, 1, "a")], 1620, 1080, BurnConfig())
    assert "PlayResX: 406" in small and "a\\Nb (x)" in small
    fs_small = int(small.split("Style: Default,")[1].split(",")[1])
    fs_big = int(big.split("Style: Default,")[1].split(",")[1])
    assert fs_small < fs_big


def test_escape_filter_value():
    assert escape_filter_value(r"C:\Users\a b\fonts") == r"C\:/Users/a b/fonts"


# ------------------------------------------------------------------ gemini
def _tr(tmp_path=None, **kw):
    cfg = TranslateConfig(cache_dir=str(tmp_path) if tmp_path else None, **kw)
    sleeps: list[float] = []
    return GeminiTranslator(cfg, client=object(), sleep=sleeps.append), sleeps


def _segs(n):
    return [Segment(i, i + 0.9, f"line {i}", "en") for i in range(n)]


def _resp(payload, finish="STOP", block=None):
    return SimpleNamespace(
        text=json.dumps(payload),
        prompt_feedback=SimpleNamespace(block_reason=block) if block else None,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))],
    )


def test_parse_response_ok_and_mismatch():
    ok = GeminiTranslator._parse_response(_resp([{"id": 1, "text": "b"}, {"id": 0, "text": "a"}]), 2)
    assert ok == ["a", "b"]
    with pytest.raises(CountMismatchError):
        GeminiTranslator._parse_response(_resp([{"id": 0, "text": "a"}]), 2)
    with pytest.raises(BlockedError):
        GeminiTranslator._parse_response(_resp([], finish="SAFETY"), 1)
    with pytest.raises(BlockedError):
        GeminiTranslator._parse_response(_resp([], block="PROHIBITED_CONTENT"), 1)


def test_translate_retries_backoff_then_succeeds(monkeypatch):
    tr, sleeps = _tr()
    calls = {"n": 0}

    def fake(batch, before, after, lang):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RetryableError("429")
        return [f"vi {s.text}" for s in batch]

    monkeypatch.setattr(tr, "_call_api", fake)
    out = tr.translate(_segs(2))
    assert [o.text for o in out] == ["vi line 0", "vi line 1"]
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]
    assert tr.stats["retries"] == 2


def test_translate_count_mismatch_splits_batch(monkeypatch):
    tr, _ = _tr()
    sizes = []

    def fake(batch, before, after, lang):
        sizes.append(len(batch))
        if len(batch) > 2:
            raise CountMismatchError("bad")
        return [f"vi {s.text}" for s in batch]

    monkeypatch.setattr(tr, "_call_api", fake)
    out = tr.translate(_segs(5))
    assert [o.text for o in out] == [f"vi line {i}" for i in range(5)]
    assert sizes[0] == 5 and max(sizes[1:]) <= 3
    assert not any(o.failed for o in out)


def test_translate_blocked_keeps_original_and_flags(monkeypatch):
    tr, _ = _tr()

    def fake(batch, before, after, lang):
        if any("line 1" == s.text for s in batch):
            raise BlockedError("SAFETY")
        return [f"vi {s.text}" for s in batch]

    monkeypatch.setattr(tr, "_call_api", fake)
    out = tr.translate(_segs(3))
    assert [o.failed for o in out] == [False, True, False]
    assert out[1].text == "line 1" and "blocked" in out[1].note
    assert tr.stats["failed_segments"] == 1 and tr.stats["blocked_batches"] >= 1


def test_translate_blocked_uses_fallback(monkeypatch):
    class Fallback:
        def translate(self, batch, before=(), after=(), source_language=None):
            return [TranslatedSegment(s.start, s.end, s.text, "fb " + s.text, s.language) for s in batch]

    cfg = TranslateConfig()
    tr = GeminiTranslator(cfg, client=object(), sleep=lambda _: None, fallback=Fallback())
    monkeypatch.setattr(tr, "_call_api", lambda *a: (_ for _ in ()).throw(BlockedError("x")))
    out = tr.translate(_segs(1))
    assert out[0].text == "fb line 0" and not out[0].failed and tr.stats["fallback_segments"] == 1


def test_translate_cache_hit_skips_api(monkeypatch, tmp_path):
    tr, _ = _tr(tmp_path)
    n = {"c": 0}

    def fake(batch, before, after, lang):
        n["c"] += 1
        return [f"vi {s.text}" for s in batch]

    monkeypatch.setattr(tr, "_call_api", fake)
    tr.translate(_segs(3))
    tr2, _ = _tr(tmp_path)
    monkeypatch.setattr(tr2, "_call_api", lambda *a: (_ for _ in ()).throw(AssertionError("should be cached")))
    out = tr2.translate(_segs(3))
    assert n["c"] == 1 and tr2.stats["cache_hits"] == 1 and out[2].text == "vi line 2"


def test_unavailable_model_switches_to_fallback_then_errors(monkeypatch, tmp_path):
    cfg = TranslateConfig(max_retries=1, fallback_models=["fb-model"], cache_dir=str(tmp_path))
    tr = GeminiTranslator(cfg, client=object(), sleep=lambda _: None)
    seen = []

    def fake(batch, before, after, lang):
        seen.append(tr._model)
        if tr._model == cfg.model:
            raise RetryableError("503")
        return [f"vi {s.text}" for s in batch]

    monkeypatch.setattr(tr, "_call_api", fake)
    out = tr.translate(_segs(2))
    assert [o.text for o in out] == ["vi line 0", "vi line 1"]
    assert seen == [cfg.model, cfg.model, "fb-model"] and tr.stats["model_switches"] == 1

    tr2 = GeminiTranslator(TranslateConfig(max_retries=0, fallback_models=["fb"]), client=object(), sleep=lambda _: None)
    monkeypatch.setattr(tr2, "_call_api", lambda *a: (_ for _ in ()).throw(RetryableError("503")))
    with pytest.raises(TranslationError, match="unavailable"):
        tr2.translate(_segs(3))


def test_auth_error_is_fatal(monkeypatch):
    tr, _ = _tr()
    monkeypatch.setattr(tr, "_call_api", lambda *a: (_ for _ in ()).throw(TranslationError("401")))
    with pytest.raises(TranslationError):
        tr.translate(_segs(2))


def test_api_key_never_in_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    orig_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: False if ".gemini_key" in str(self) else orig_exists(self))
    tr = GeminiTranslator(TranslateConfig(), sleep=lambda _: None)
    with pytest.raises(TranslationError) as ei:
        tr.translate(_segs(1))
    assert "GEMINI_API_KEY" in str(ei.value)


def test_config_validation():
    with pytest.raises(ValueError):
        TranslateConfig(batch_size=0).validate()
    with pytest.raises(ValueError):
        SegmentConfig(min_duration=5, max_duration=2).validate()
    SubtitleConfig().validate()


# ---------------------------------------------------------------- pipeline
class FakeAsr:
    def __init__(self, segs, lang="en"):
        self.segs, self.lang = segs, lang

    def transcribe(self, wav, cfg, on_segment=None, should_cancel=None):
        return AsrResult(segments=self.segs, language=self.lang, language_probability=0.99)


class FakeTranslator:
    stats = {"requests": 0}

    def translate(self, batch, before=(), after=(), source_language=None):
        self.stats["requests"] += 1
        return [TranslatedSegment(s.start, s.end, s.text, "VI: " + s.text, s.language) for s in batch]


@pytest.fixture()
def tiny_video(tmp_path):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg not available")
    p = tmp_path / "in video (1).mp4"  # spaces + parentheses on purpose
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=360x640:d=4:r=10",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-shortest", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(p)], check=True)
    return p


@pytest.fixture()
def silent_video(tmp_path):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg not available")
    p = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=160x160:d=1:r=5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


def test_pipeline_end_to_end_with_fakes(tiny_video, tmp_path):
    asr = FakeAsr([Segment(0.2, 1.8, "Hello there my friend", "en"), Segment(2.0, 3.5, "How are you today", "en")])
    cfg = SubtitleConfig()
    cfg.burn.font_name = "Arial"
    pipe = SubtitlePipeline(cfg, asr=asr, translator=FakeTranslator())
    out = tmp_path / "out dir" / "res.mp4"
    rep = pipe.run(tiny_video, output=out)
    assert out.exists() and rep.detected_language == "en" and rep.cues == 2
    assert not rep.skipped_translation
    assert rep.outputs["srt_original"].endswith(".en.srt") and rep.outputs["srt_translated"].endswith(".vi.srt")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True).stdout
    assert "video" in probe and "audio" in probe  # audio kept
    assert read_srt(rep.outputs["srt_translated"])[0][2].startswith("VI:")


def test_pipeline_skips_translation_for_vietnamese(tiny_video, tmp_path):
    asr = FakeAsr([Segment(0.2, 1.8, "Xin chào các bạn", "vi")], lang="vi")
    cfg = SubtitleConfig()
    cfg.burn_in = False
    rep = SubtitlePipeline(cfg, asr=asr, translator=None).run(tiny_video, out_dir=tmp_path / "o")
    assert rep.skipped_translation and "video" not in rep.outputs


def test_pipeline_no_audio_raises_clear_error(silent_video, tmp_path):
    from ecoup.subtitle.audio import NoAudioError
    with pytest.raises(NoAudioError):
        SubtitlePipeline(SubtitleConfig(), asr=FakeAsr([]), translator=FakeTranslator()).run(silent_video, out_dir=tmp_path)


def test_pipeline_empty_asr_and_cancel(tiny_video, tmp_path):
    cfg = SubtitleConfig()
    cfg.burn_in = False
    rep = SubtitlePipeline(cfg, asr=FakeAsr([]), translator=FakeTranslator()).run(tiny_video, out_dir=tmp_path / "e")
    assert rep.cues == 0 and any("no speech" in w for w in rep.warnings)

    class CancellingAsr(FakeAsr):
        def transcribe(self, wav, cfg, on_segment=None, should_cancel=None):
            pipe.cancel()
            return super().transcribe(wav, cfg)

    pipe = SubtitlePipeline(cfg, asr=CancellingAsr([Segment(0, 1, "x y z", "en")]), translator=FakeTranslator())
    assert pipe.run(tiny_video, out_dir=tmp_path / "c").cancelled


def test_pipeline_with_custom_srt_bypasses_asr(tiny_video, tmp_path):
    # Tests preview/custom SRT execution (bypasses ASR and audio extraction)
    srt_file = tmp_path / "manual.srt"
    write_srt(srt_file, [(0.5, 2.5, "Custom manual line 1"), (3.0, 5.0, "Custom manual line 2")])
    cfg = SubtitleConfig()
    cfg.burn_in = False
    pipe = SubtitlePipeline(cfg, asr=None, translator=FakeTranslator())
    rep = pipe.run(tiny_video, out_dir=tmp_path / "custom_out", custom_srt=srt_file)
    assert rep.cues == 2
    assert "audio" not in rep.timings_s and "asr" not in rep.timings_s
    assert "srt_translated" in rep.outputs
    tr_srt = read_srt(rep.outputs["srt_translated"])
    assert tr_srt[0][2].startswith("VI: Custom manual line 1")


def test_pipeline_transcribe_only(tiny_video, tmp_path):
    # Tests transcribe_only for human review
    asr = FakeAsr([Segment(0.5, 2.0, "First spoken words", "en")], lang="en")
    cfg = SubtitleConfig()
    pipe = SubtitlePipeline(cfg, asr=asr, translator=FakeTranslator())
    srt_path, srt_text, rep = pipe.transcribe_only(tiny_video, out_dir=tmp_path / "review")
    assert srt_path.exists()
    assert "First spoken words" in srt_text
    assert rep.cues == 1


def test_lyric_snapping():
    from ecoup.subtitle.snapping import parse_raw_lyrics, snap_lyrics_to_segments
    raw_lyric = """[Verse 1]
Baby, come near me now
You see this your love, don't tie me down
Call me your prisoner"""
    lines = parse_raw_lyrics(raw_lyric)
    assert len(lines) == 3
    assert lines[0] == "Baby, come near me now"

    # Whisper slightly misheard
    whisper_segs = [
        Segment(0.0, 2.0, "Baby come near me now"),
        Segment(2.2, 4.5, "You see this love dont tie me down"),
        Segment(4.8, 6.0, "Call me your prisoner"),
    ]
    snapped = snap_lyrics_to_segments(whisper_segs, raw_lyric)
    assert snapped[1].text == "You see this your love, don't tie me down"


def test_pipeline_with_demucs_mock(tiny_video, tmp_path, monkeypatch):
    called = []
    def fake_extract_vocals(media_path, out_wav_path, sample_rate=16000):
        called.append(media_path)
        p = Path(out_wav_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFFdummywavdata")
        return p

    import ecoup.subtitle.audio
    monkeypatch.setattr(ecoup.subtitle.audio, "extract_vocals", fake_extract_vocals)

    cfg = SubtitleConfig()
    cfg.asr.use_demucs = True
    cfg.burn_in = False
    asr = FakeAsr([Segment(0.5, 2.0, "Vocal line", "en")], lang="en")
    pipe = SubtitlePipeline(cfg, asr=asr, translator=FakeTranslator())
    rep = pipe.run(tiny_video, out_dir=tmp_path / "demucs_test")
    assert len(called) == 1
    assert "audio_hq.wav" in str(called[0])
    assert rep.demucs_applied is True
    assert rep.cues == 1


def test_pipeline_demucs_fallback_on_failure(tiny_video, tmp_path, monkeypatch):
    def failing_extract_vocals(media_path, out_wav_path, sample_rate=16000):
        raise RuntimeError("CUDA Out of Memory in Demucs")

    import ecoup.subtitle.audio
    monkeypatch.setattr(ecoup.subtitle.audio, "extract_vocals", failing_extract_vocals)

    cfg = SubtitleConfig()
    cfg.asr.use_demucs = True
    cfg.burn_in = False
    asr = FakeAsr([Segment(0.5, 2.0, "Fallback line", "en")], lang="en")
    pipe = SubtitlePipeline(cfg, asr=asr, translator=FakeTranslator())
    rep = pipe.run(tiny_video, out_dir=tmp_path / "demucs_fail_test")
    assert rep.demucs_applied is False
    assert any("Demucs vocal separation warning" in w for w in rep.warnings)
    assert rep.cues == 1


def test_word_regroup_splits_across_pause_and_punctuation():
    cfg = SegmentConfig(max_duration=5.0, max_word_gap=0.7, lead_in=0.0)
    # Simulates ASMR / Talkshow segment spanning a long pause between words
    words = [
        WordTiming(1.0, 1.4, "Hello"),
        WordTiming(1.45, 1.9, "everyone."),
        WordTiming(4.5, 4.9, "Look"),
        WordTiming(4.95, 5.4, "over"),
        WordTiming(5.45, 5.9, "here"),
    ]
    seg = Segment(start=1.0, end=8.5, text="Hello everyone. Look over here", language="en", words=words)
    out = normalize_segments([seg], cfg)
    assert len(out) == 2
    assert out[0].text == "Hello everyone."
    assert out[0].start == 1.0 and out[0].end <= 2.3  # bounded by max_tail_extend=0.4
    assert out[1].text == "Look over here"
    assert out[1].start == 4.5 and out[1].end <= 6.3
    validate_timeline([(s.start, s.end) for s in out])


def test_word_regroup_clamps_anomalous_single_word_silence():
    cfg = SegmentConfig(max_duration=5.0, max_word_duration=2.0, max_tail_extend=0.4)
    # Whisper attached 10s of leading silence to "Now" and 6s of trailing silence to "go."
    words = [
        WordTiming(10.0, 20.5, " Now"),
        WordTiming(20.55, 21.0, " let's"),
        WordTiming(21.05, 27.5, " go."),
    ]
    seg = Segment(start=10.0, end=27.5, text="Now let's go.", language="en", words=words)
    out = regroup_segment_by_words(seg, cfg)
    assert len(out) == 1
    assert out[0].text == "Now let's go."
    assert out[0].start >= 18.0
    assert out[0].end <= 23.2


def test_normalize_caps_tail_extension_with_max_tail_extend():
    cfg = SegmentConfig(min_duration=0.8, max_duration=5.0, max_chars_per_second=5.0, max_tail_extend=0.4)
    # 20 chars -> reading speed need = 4.0s, but raw segment is only 1.5s; must not stretch 2.5s into silence
    seg = Segment(start=1.0, end=2.5, text="Short spoken phrase.")
    out = normalize_segments([seg], cfg)
    assert len(out) == 1
    assert out[0].end <= 2.91


def test_asr_config_defaults_and_low_vram_compute_type(monkeypatch):
    import sys

    cfg = AsrConfig()
    assert cfg.audio_mode == "off"
    assert cfg.word_timestamps is True
    AsrConfig(audio_mode="soft").validate()
    with pytest.raises(ValueError):
        AsrConfig(audio_mode="invalid").validate()

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda: (3 * 1024**3, 4 * 1024**3),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    assert _resolve_compute_type("cuda", "auto", "large-v3") == "int8_float16"
    assert _resolve_compute_type("cuda", "auto", "base") == "float16"

    fake_cuda.mem_get_info = lambda: (14 * 1024**3, 15 * 1024**3)
    assert _resolve_compute_type("cuda", "auto", "large-v3") == "float16"
    assert _resolve_compute_type("cuda", "float16", "large-v3") == "float16"

    # Without PyTorch installed, _resolve_compute_type falls back to _gpu_total_gb (nvidia-smi)
    import ecoup.subtitle.asr as asr_mod
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(asr_mod, "_gpu_total_gb", lambda: 4.0)
    assert _resolve_compute_type("cuda", "auto", "large-v3") == "int8_float16"
    monkeypatch.setattr(asr_mod, "_gpu_total_gb", lambda: 15.0)
    assert _resolve_compute_type("cuda", "auto", "large-v3") == "float16"


def test_translate_404_skips_to_fallback_and_reports_all_errors(tmp_path):
    default_tcfg = TranslateConfig()
    assert "gemini-2.5-flash-lite" not in default_tcfg.fallback_models

    # 1. Primary 404 -> immediately switches to fallback without retry sleep
    cfg = TranslateConfig(model="bad-model", fallback_models=["good-model"], max_retries=2, cache_dir=str(tmp_path))
    sleeps: list[float] = []
    tr = GeminiTranslator(cfg, client=object(), sleep=sleeps.append)

    def fake_ok(batch, before, after, lang):
        if tr._model == "bad-model":
            raise ModelNotFoundError("404 NOT_FOUND")
        return [f"vi {s.text}" for s in batch]

    tr._call_api = fake_ok
    out = tr.translate(_segs(2))
    assert [o.text for o in out] == ["vi line 0", "vi line 1"]
    assert sleeps == [] and tr.stats["model_switches"] == 1

    # 2. Primary 503 + fallback 404 -> final error includes BOTH models' errors
    cfg2 = TranslateConfig(model="primary-m", fallback_models=["old-m"], max_retries=0, cache_dir=str(tmp_path))
    tr2 = GeminiTranslator(cfg2, client=object(), sleep=lambda _: None)

    def fake_both(batch, before, after, lang):
        if tr2._model == "primary-m":
            raise RetryableError("503 UNAVAILABLE")
        raise ModelNotFoundError("404 deprecated")

    tr2._call_api = fake_both
    with pytest.raises(TranslationError) as ei:
        tr2.translate(_segs(2))
    msg = str(ei.value)
    assert "primary-m: 503 UNAVAILABLE" in msg
    assert "old-m: 404 deprecated" in msg


def test_word_regroup_preserves_multichar_cjk_duration():
    cfg = SegmentConfig(max_duration=5.0, max_word_duration=2.0)
    words = [
        WordTiming(10.0, 12.16, "插道具留白漿"),  # 6 CJK chars -> word_max = 2.7s, must NOT be chopped to 0.96s
        WordTiming(14.0, 16.22, "珠光絲襪"),      # 4 CJK chars -> 2.22s <= 2.0? wait: 4*0.45=1.8 -> 2.0, clamped to ~1.4-2.0
    ]
    seg = Segment(start=10.0, end=16.22, text="插道具留白漿 珠光絲襪", language="zh", words=words)
    out = regroup_segment_by_words(seg, cfg)
    assert len(out) == 2
    assert abs((out[0].end - out[0].start) - 2.16) < 1e-3
    assert (out[1].end - out[1].start) >= 1.4
    # Single-char CJK tokens must join without spaces
    joined = regroup_segment_by_words(
        Segment(0.0, 1.5, "我愛你", "zh", [WordTiming(0.0, 0.5, "我"), WordTiming(0.5, 1.0, "愛"), WordTiming(1.0, 1.5, "你")]),
        cfg,
    )
    assert joined[0].text == "我愛你"


def test_detect_language_from_speech_skips_silent_intro():
    import numpy as np
    from ecoup.subtitle.asr import _detect_language_from_speech

    sr = 16000
    # 35s silent intro + 30s active speech (sine wave)
    audio = np.concatenate([
        np.zeros(35 * sr, dtype=np.float32),
        0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 30, 30 * sr, endpoint=False)).astype(np.float32),
    ])

    class FakeModel:
        def detect_language(self, arr, vad_filter=False, **kw):
            if vad_filter:
                raise ValueError("empty vad")
            # Active sample should have non-zero energy
            if float(np.mean(arr ** 2)) > 1e-4:
                return "zh", 0.93, []
            return "nn", 0.40, []

    lang, prob = _detect_language_from_speech(FakeModel(), audio, sr=sr)
    assert lang == "zh" and prob == pytest.approx(0.93)


def test_discover_videos_in_folder(tmp_path):
    from ecoup.subtitle.queue import discover_videos_in_folder

    root = tmp_path / "videos"
    sub = root / "nested"
    work = root / ".sub_work_clip1"
    sub.mkdir(parents=True)
    work.mkdir(parents=True)

    v1 = root / "B_clip.mp4"
    v2 = root / "a_clip.MKV"
    v_sub = root / "a_clip_sub.mp4"
    v_sub_upper = root / "B_clip_SUB.mkv"
    txt = root / "notes.txt"
    v_nested = sub / "deep.mov"
    v_nested_sub = sub / "deep_sub.mp4"
    v_work = work / "temp.mp4"

    for p in (v1, v2, v_sub, v_sub_upper, txt, v_nested, v_nested_sub, v_work):
        p.write_bytes(b"data")

    non_rec = discover_videos_in_folder(root, recursive=False, skip_subbed=True)
    assert [p.name for p in non_rec] == ["a_clip.MKV", "B_clip.mp4"]

    rec = discover_videos_in_folder(root, recursive=True, skip_subbed=True)
    assert [p.relative_to(root).as_posix() for p in rec] == [
        "a_clip.MKV",
        "B_clip.mp4",
        "nested/deep.mov",
    ]

    with_subbed = discover_videos_in_folder(root, recursive=False, skip_subbed=False)
    assert [p.name for p in with_subbed] == [
        "a_clip.MKV",
        "a_clip_sub.mp4",
        "B_clip.mp4",
        "B_clip_SUB.mkv",
    ]


def test_build_sub_output_path(tmp_path):
    from ecoup.subtitle.queue import build_sub_output_path

    base = tmp_path / "in_dir"
    nested = base / "ep01"
    vid = nested / "Tập 1 中文测试.mkv"

    # Default: alongside original video with <stem>_sub.mp4
    out_default = build_sub_output_path(vid)
    assert out_default == nested / "Tập 1 中文测试_sub.mp4"

    # Custom flat output_dir
    custom_out = tmp_path / "out_dir"
    out_flat = build_sub_output_path(vid, output_dir=custom_out)
    assert out_flat == custom_out / "Tập 1 中文测试_sub.mp4"

    # Custom output_dir preserving subdirs
    out_pres = build_sub_output_path(
        vid, output_dir=custom_out, base_input_dir=base, preserve_subdirs=True
    )
    assert out_pres == custom_out / "ep01" / "Tập 1 中文测试_sub.mp4"


def test_cli_subtitle_folder_batch(tmp_path, monkeypatch, capsys):
    import json
    from ecoup import cli
    from ecoup.subtitle.pipeline import SubtitlePipeline
    from ecoup.subtitle.report import SubtitleReport

    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir()
    (in_dir / "ep1.mp4").write_bytes(b"v1")
    (in_dir / "ep2.mkv").write_bytes(b"v2")
    (in_dir / "ep3.mov").write_bytes(b"v3")
    (in_dir / "ep1_sub.mp4").write_bytes(b"already_sub")

    calls: list[tuple[str, str, str]] = []

    def fake_run(self, video, output=None, out_dir=None, custom_srt=None):
        calls.append((str(video), str(output), str(out_dir)))
        if Path(video).name == "ep2.mkv":
            raise RuntimeError("simulated decode error")
        rep = SubtitleReport(video=str(video))
        rep.cues = 12
        rep.outputs = {"video": str(output)}
        return rep

    monkeypatch.setattr(SubtitlePipeline, "run", fake_run)

    rc = cli.main(["subtitle", "-i", str(in_dir), "--out-dir", str(out_dir)])
    capsys.readouterr()  # capture output cleanly if needed
    assert rc == 1  # ep2 failed, but ep1 and ep3 still ran
    assert len(calls) == 3
    assert [Path(c[0]).name for c in calls] == ["ep1.mp4", "ep2.mkv", "ep3.mov"]
    assert [Path(c[1]) for c in calls] == [
        out_dir / "ep1_sub.mp4",
        out_dir / "ep2_sub.mp4",
        out_dir / "ep3_sub.mp4",
    ]


def test_gui_subtitle_queue_folder_and_naming(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(MainWindow, "_init_hardware_info", lambda self: None)
    monkeypatch.setattr(MainWindow, "_vc_refresh_bank_ui", lambda self: None)

    folder = tmp_path / "gui_videos"
    folder.mkdir()
    (folder / "clip_one.mp4").write_bytes(b"a")
    (folder / "clip_two.mkv").write_bytes(b"b")
    (folder / "clip_one_sub.mp4").write_bytes(b"skip_me")

    win = MainWindow()
    try:
        added = win._add_sub_folder(folder, recursive=False)
        assert added == 2
        assert win.sub_queue_table.rowCount() == 2
        assert win.sub_queue_table.item(0, 1).text() == "clip_one_sub.mp4"
        assert win.sub_queue_table.item(1, 1).text() == "clip_two_sub.mp4"
        assert win.sub_queue_items[0].output_path == folder / "clip_one_sub.mp4"

        # Adding the same folder again deduplicates
        assert win._add_sub_folder(folder, recursive=False) == 0
        assert win.sub_queue_table.rowCount() == 2

        # Changing output dir updates pending output paths
        custom_out = tmp_path / "custom_out"
        win.sub_out_dir_edit.setText(str(custom_out))
        assert win.sub_queue_items[0].output_path == custom_out / "clip_one_sub.mp4"
        assert win.sub_queue_items[1].output_path == custom_out / "clip_two_sub.mp4"

        # Clear all empties the queue
        win._clear_all_sub_items()
        assert win.sub_queue_table.rowCount() == 0
        assert len(win.sub_queue_items) == 0
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_extract_audio_uses_aresample_async(tmp_path, monkeypatch):
    import ecoup.subtitle.audio as audio_mod

    vid = tmp_path / "live.mp4"
    wav = tmp_path / "out.wav"
    vid.write_bytes(b"v")
    monkeypatch.setattr(audio_mod, "has_audio", lambda _: True)
    monkeypatch.setattr(audio_mod.shutil, "which", lambda name: "ffmpeg")

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen_cmds.append(cmd)
        wav.write_bytes(b"RIFF")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(audio_mod.subprocess, "run", fake_run)

    # 1. Real PTS gaps matching video -> include aresample=async=1:first_pts=0
    monkeypatch.setattr(audio_mod, "probe_audio_sync_gaps", lambda _: {"has_audio": True, "has_audio_gaps": True})
    audio_mod.extract_audio(vid, wav)
    assert "-af" in seen_cmds[-1]
    assert seen_cmds[-1][seen_cmds[-1].index("-af") + 1] == "aresample=async=1:first_pts=0"

    # 2. Clean or bogus-PTS stream -> omit -af so no artificial silence is injected
    monkeypatch.setattr(audio_mod, "probe_audio_sync_gaps", lambda _: {"has_audio": True, "has_audio_gaps": False})
    audio_mod.extract_audio(vid, wav)
    assert "-af" not in seen_cmds[-1]


def test_probe_audio_sync_gaps_distinguishes_real_gaps_vs_bogus_pts(monkeypatch):
    import json
    import ecoup.subtitle.audio as audio_mod

    monkeypatch.setattr(audio_mod.shutil, "which", lambda name: "ffprobe")

    def run_case(v_dur, a_dur, a_nb_frames, a_sr=48000, a_start=0.0):
        payload = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": str(v_dur)},
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "duration": str(a_dur),
                    "nb_frames": str(a_nb_frames),
                    "sample_rate": str(a_sr),
                    "start_time": str(a_start),
                },
            ]
        }
        monkeypatch.setattr(
            audio_mod.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr=""),
        )
        return audio_mod.probe_audio_sync_gaps("dummy.mp4")

    # Case A: V=366.6s, A_pts=366.53s, A_raw~327.42s -> real dropout gaps aligned with V
    res_a = run_case(366.60, 366.53, 15348, a_sr=48000)
    assert res_a["has_audio_gaps"] is True
    assert res_a["gap_seconds"] > 38.0

    # Case B: V=3007.5s, A_pts=3017.56s, A_raw~3005.08s -> A_pts overshoots V while A_raw matches V (do NOT pad!)
    res_b = run_case(3007.50, 3017.56, 129418, a_sr=44100)
    assert res_b["has_audio_gaps"] is False

    # Case C: Broken source V=218.0s vs A=743.55s (no gaps, huge A/V mismatch)
    res_c = run_case(218.00, 743.55, 32022, a_sr=44100)
    assert res_c["has_audio_gaps"] is False
    assert res_c["source_av_mismatch_s"] > 500.0


def test_burn_uses_vfr_and_reencodes_gapped_audio(tmp_path, monkeypatch):
    import ecoup.subtitle.burn as burn_mod

    vid = tmp_path / "vfr_live.mp4"
    ass = tmp_path / "sub.ass"
    out_clean = tmp_path / "clean_sub.mp4"
    out_gapped = tmp_path / "gapped_sub.mp4"
    vid.write_bytes(b"v")
    ass.write_text("[Script Info]\nTitle: test\n", encoding="utf-8")

    monkeypatch.setattr(burn_mod.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(burn_mod, "_video_sync_args", lambda ff: ["-fps_mode", "vfr"])

    cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"mp4")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(burn_mod.subprocess, "run", fake_run)

    # 1. Clean video -> -fps_mode vfr + -c:a copy
    monkeypatch.setattr(burn_mod, "probe_audio_sync_gaps", lambda _: {"has_audio": True, "has_audio_gaps": False})
    burn_mod.burn_subtitles(vid, ass, out_clean)
    assert "-fps_mode" in cmds[-1] and cmds[-1][cmds[-1].index("-fps_mode") + 1] == "vfr"
    assert "-c:a" in cmds[-1] and cmds[-1][cmds[-1].index("-c:a") + 1] == "copy"

    # 2. Gapped audio -> -fps_mode vfr + aresample async + aac re-encode
    monkeypatch.setattr(burn_mod, "probe_audio_sync_gaps", lambda _: {"has_audio": True, "has_audio_gaps": True, "gap_seconds": 39.1})
    burn_mod.burn_subtitles(vid, ass, out_gapped)
    assert "-fps_mode" in cmds[-1] and cmds[-1][cmds[-1].index("-fps_mode") + 1] == "vfr"
    assert "-af" in cmds[-1] and cmds[-1][cmds[-1].index("-af") + 1] == "aresample=async=1:first_pts=0"
    assert "-c:a" in cmds[-1] and cmds[-1][cmds[-1].index("-c:a") + 1] == "aac"


def test_regroup_does_not_orphan_cjk_trailing_particle_and_merges_tiny_fragments():
    cfg = SegmentConfig(max_duration=5.5, max_word_gap=0.85, max_chars_per_line=10, max_lines=1)
    # 10 chars already hit char_budget=10, followed immediately by trailing particle "了"
    words = [
        WordTiming(0.0, 0.8, "我说我表面用跳蛋"),
        WordTiming(0.8, 1.3, "止痒"),
        WordTiming(1.3, 1.5, "了"),
        WordTiming(1.5, 2.3, "可是里面不行"),
    ]
    seg = Segment(0.0, 2.3, "我说我表面用跳蛋止痒了可是里面不行", "zh", words=words)
    out = regroup_segment_by_words(seg, cfg)
    assert any(s.text.endswith("止痒了") for s in out)
    assert not any(s.text.startswith("了") for s in out)

    # Tiny 2-char orphan fragment merges cleanly into the adjacent segment
    norm_cfg = SegmentConfig(min_duration=0.8, max_duration=5.5, merge_gap=0.3)
    merged = normalize_segments(
        [
            Segment(1.0, 2.1, "我用", language="zh"),  # 1.1s >= min_duration, but <= 3 CJK chars & no sentence punct
            Segment(2.2, 3.6, "玻璃棒试试", language="zh"),
        ],
        norm_cfg,
    )
    assert len(merged) == 1
    assert merged[0].text == "我用玻璃棒试试"


def test_pipeline_passes_translated_context_across_batches(tiny_video):
    from ecoup.subtitle.translate.gemini import GeminiTranslator

    segs = [
        Segment(0.1, 0.9, "我忍不住了", "zh"),
        Segment(1.0, 1.8, "我受不了了", "zh"),
        Segment(1.9, 2.8, "帮帮我吧", "zh"),
        Segment(2.9, 3.8, "好不好", "zh"),
    ]
    recorded_before: list[list[TranslatedSegment]] = []

    class RecordingTranslator:
        stats = {"requests": 0}

        def translate(self, batch, before=(), after=(), source_language=None):
            self.stats["requests"] += 1
            recorded_before.append(list(before))
            return [TranslatedSegment(s.start, s.end, s.text, f"VI({s.text})", s.language) for s in batch]

    cfg = SubtitleConfig()
    cfg.burn_in = False
    cfg.translate.batch_size = 2
    cfg.translate.context_segments = 2

    out_dir = tiny_video.parent / "ctx_out"
    SubtitlePipeline(cfg, asr=FakeAsr(segs, lang="zh"), translator=RecordingTranslator()).run(tiny_video, out_dir=out_dir)

    assert len(recorded_before) == 2
    assert recorded_before[0] == []
    assert len(recorded_before[1]) == 2
    assert all(isinstance(x, TranslatedSegment) for x in recorded_before[1])
    prompt_str = GeminiTranslator._user_prompt(segs[2:4], recorded_before[1], [])
    assert "我忍不住了  =>  VI(我忍不住了)" in prompt_str
    assert "Previous lines with their translations" in prompt_str


def test_lead_in_and_acoustic_onset_snapping(tmp_path):
    import math
    import struct
    import wave
    from ecoup.subtitle.segments import snap_segments_to_speech_onset

    # 1. Lead-in pulls start 0.18s earlier without overlapping prev.end or dropping < 0
    cfg = SegmentConfig(min_duration=0.8, max_duration=5.5, lead_in=0.18, max_onset_snap=0.80)
    out = normalize_segments(
        [
            Segment(0.05, 1.50, "First sentence."),
            Segment(1.55, 3.00, "Second sentence."),
            Segment(5.00, 6.20, "Third sentence."),
        ],
        cfg,
    )
    assert out[0].start == pytest.approx(0.0)
    assert out[1].start == pytest.approx(1.50)  # clamped cleanly to prev.end
    assert out[2].start == pytest.approx(4.82)  # 5.00 - 0.18

    # 2. Synthetic WAV: silence [0..2.0s], tone [2.0..4.0s], silence [4.0..5.5s]
    wav_path = tmp_path / "onset.wav"
    sr = 16000
    samples: list[int] = []
    for i in range(int(5.5 * sr)):
        t = i / sr
        if 2.0 <= t < 4.0:
            val = int(0.35 * 32767 * math.sin(2.0 * math.pi * 440.0 * t))
        else:
            val = 0
        samples.append(val)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    # Late Whisper cue starting at 2.55s (0.55s after actual speech onset at 2.00s)
    normed = normalize_segments([Segment(2.55, 4.0, "Late speech")], cfg)
    snapped = snap_segments_to_speech_onset(normed, wav_path, cfg)
    assert 1.50 <= snapped[0].start <= 2.00

    # 3. Invalid/dummy WAV falls back gracefully without error
    bad_wav = tmp_path / "dummy.wav"
    bad_wav.write_bytes(b"RIFFdummy")
    unchanged = snap_segments_to_speech_onset(normed, bad_wav, cfg)
    assert unchanged[0].start == normed[0].start





