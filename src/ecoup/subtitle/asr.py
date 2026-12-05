"""Speech recognition with faster-whisper (optional dependency)."""

from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from .config import AsrConfig
from .segments import Segment, WordTiming


@dataclass
class AsrResult:
    segments: list[Segment]
    language: Optional[str]
    language_probability: float = 0.0
    duration_s: float = 0.0
    elapsed_s: float = 0.0
    peak_vram_gb: Optional[float] = None


_WIN_DLL_HANDLES: list = []


def _preload_cuda12_libs() -> None:
    """ctranslate2 needs CUDA 12 cuBLAS/cuDNN. Load pip wheels ``nvidia-cublas-cu12`` /
    ``nvidia-cudnn-cu12`` by path on Linux (RTLD_GLOBAL) and Windows (add_dll_directory + PATH)."""
    import ctypes
    import glob
    import importlib.util
    import os

    if os.name == "nt":
        for pkg in ("nvidia.cublas", "nvidia.cudnn"):
            try:
                spec = importlib.util.find_spec(pkg)
            except Exception:
                spec = None
            if not spec or not spec.submodule_search_locations:
                continue
            bin_dir = os.path.join(list(spec.submodule_search_locations)[0], "bin")
            if os.path.isdir(bin_dir):
                if hasattr(os, "add_dll_directory"):
                    try:
                        _WIN_DLL_HANDLES.append(os.add_dll_directory(bin_dir))
                    except OSError:
                        pass
                cur_path = os.environ.get("PATH", "")
                if bin_dir not in cur_path.split(os.pathsep):
                    os.environ["PATH"] = bin_dir + os.pathsep + cur_path
        return

    if os.name != "posix":
        return
    for pkg, patterns in (("nvidia.cublas", ["libcublasLt.so.12", "libcublas.so.12"]),
                          ("nvidia.cudnn", ["libcudnn.so.9"])):
        try:
            spec = importlib.util.find_spec(pkg)
        except Exception:
            spec = None
        if not spec or not spec.submodule_search_locations:
            continue
        lib_dir = os.path.join(list(spec.submodule_search_locations)[0], "lib")
        for pat in patterns:
            for f in glob.glob(os.path.join(lib_dir, pat)):
                try:
                    ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _gpu_total_gb() -> Optional[float]:
    """Total GPU VRAM (GiB) via PyTorch or nvidia-smi fallback; None if unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            _, total_bytes = torch.cuda.mem_get_info()
            return float(total_bytes) / (1024 ** 3)
    except Exception:
        pass
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False).stdout.strip().splitlines()
        return float(out[0]) / 1024.0 if out else None
    except Exception:
        return None


def _gpu_used_gb() -> Optional[float]:
    """GPU memory currently used (GiB) according to nvidia-smi; None if unavailable."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False).stdout.strip().splitlines()
        return float(out[0]) / 1024.0 if out else None
    except Exception:
        return None


_HALLUCINATION_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"^thanks for watching!?\.?$",
        r"^thank you for watching!?\.?$",
        r"^thanks for watching this video!?\.?$",
        r"^thank you!?\.?$",
        r"^thanks!?\.?$",
        r"^thank you very much!?\.?$",
        r"hãy subscribe cho kênh",
        r"subscribe for more",
        r"đăng ký kênh để không bỏ lỡ",
        r"^like and subscribe!?\.?$",
        r"^please subscribe!?\.?$",
        r"kênh la la school",
        r"^시청해\s*주셔서\s*감사합니다!?\.?$",
        r"^구독과\s*좋아요.*$",
        r"^mbc\s*뉴스.*$",
        r"^ご視聴ありがとうございました!?\.?$",
    ]
]


def _resolve_compute_type(device: str, requested: str, model_name: str) -> str:
    """Choose an optimal compute type, dropping heavy models to int8_float16 on <= 6.5 GB GPUs."""
    if requested != "auto":
        return requested
    if device != "cuda":
        return "int8"
    total_gb = _gpu_total_gb()
    low = (model_name or "").lower()
    if total_gb is not None and total_gb <= 6.5 and low.startswith(("large", "medium", "distil-large")):
        return "int8_float16"
    return "float16"


def _extract_word_timings(raw_seg: object, offset_s: float = 0.0) -> Optional[list[WordTiming]]:
    raw_words = getattr(raw_seg, "words", None)
    if not raw_words:
        return None
    words: list[WordTiming] = []
    for w in raw_words:
        txt = str(getattr(w, "word", "") or "")
        if not txt.strip():
            continue
        words.append(
            WordTiming(
                start=round(offset_s + float(w.start), 3),
                end=round(offset_s + float(w.end), 3),
                word=txt,
                probability=float(getattr(w, "probability", 1.0)),
            )
        )
    return words or None


def _detect_language_from_speech(model, audio_arr, sr: int = 16000) -> tuple[Optional[str], float]:
    """Detect language from actual speech segments rather than a potentially silent 0-30s intro."""
    import numpy as np

    if len(audio_arr) == 0:
        return None, 0.0

    best_lang: Optional[str] = None
    best_prob: float = 0.0

    # Step A: VAD-filtered language detection across up to 4 speech chunks
    try:
        lang, prob, _ = model.detect_language(
            audio_arr,
            vad_filter=True,
            vad_parameters=dict(threshold=0.35, min_silence_duration_ms=400),
            language_detection_segments=4,
            language_detection_threshold=0.70,
        )
        best_lang, best_prob = lang, float(prob or 0.0)
    except Exception:
        pass

    # Step B: If VAD found nothing or confidence is weak (e.g. quiet ASMR / noisy intro),
    # sample up to 3 highest-energy 30s windows across the audio.
    if best_lang is None or best_prob < 0.55:
        try:
            n_sec = len(audio_arr) // sr
            if n_sec > 0:
                rms = np.sqrt(np.mean(audio_arr[: n_sec * sr].reshape(n_sec, sr) ** 2, axis=1))
                win = min(30, n_sec)
                if win == n_sec:
                    sample = audio_arr
                    n_segs = 1
                else:
                    step = max(1, win // 2)
                    cands = [
                        (float(np.mean(rms[s : s + win])), s)
                        for s in range(0, n_sec - win + 1, step)
                    ]
                    cands.sort(reverse=True)
                    chosen: list[int] = []
                    for _, s in cands:
                        if all(abs(s - prev) >= win for prev in chosen):
                            chosen.append(s)
                            if len(chosen) == 3:
                                break
                    chosen.sort()
                    sample = np.concatenate([audio_arr[s * sr : (s + win) * sr] for s in chosen])
                    n_segs = len(chosen)
                lang2, prob2, _ = model.detect_language(
                    sample,
                    vad_filter=False,
                    language_detection_segments=n_segs,
                    language_detection_threshold=0.70,
                )
                if float(prob2 or 0.0) > best_prob:
                    best_lang, best_prob = lang2, float(prob2 or 0.0)
        except Exception:
            pass

    return best_lang, best_prob


def _is_hallucination(text: str) -> bool:
    clean = re.sub(r"\s+", " ", text.strip()).lower()
    return any(p.search(clean) for p in _HALLUCINATION_PATTERNS)


def _load_wav_float32(path):
    """Read a 16-bit PCM mono WAV into a float32 numpy array in [-1, 1]."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM WAV.")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


class AsrBackend(Protocol):
    def transcribe(self, wav_path: str, cfg: AsrConfig,
                   on_segment: Optional[Callable[[float], None]] = None,
                   should_cancel: Optional[Callable[[], bool]] = None) -> AsrResult: ...


class FasterWhisperBackend:
    """Loads the model, transcribes, then releases it (GPU memory is freed afterwards)."""

    def transcribe(self, wav_path, cfg, on_segment=None, should_cancel=None) -> AsrResult:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "faster-whisper is not installed. Install the optional extra: pip install 'ecoup[subtitle]'"
            ) from exc

        _preload_cuda12_libs()

        device = cfg.device
        if device == "auto":
            has_cuda = False
            try:
                import torch
                has_cuda = bool(torch.cuda.is_available())
            except Exception:
                has_cuda = False
            if not has_cuda:
                try:
                    import ctranslate2
                    has_cuda = ctranslate2.get_cuda_device_count() > 0
                except Exception:
                    has_cuda = False
            device = "cuda" if has_cuda else "cpu"
        compute = _resolve_compute_type(device, cfg.compute_type, cfg.model)

        base_used = _gpu_used_gb() if device == "cuda" else None
        t0 = time.time()
        try:
            model = WhisperModel(cfg.model, device=device, compute_type=compute)
        except Exception as exc:
            if device == "cuda" and compute == "float16" and "out of memory" in str(exc).lower():
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                model = WhisperModel(cfg.model, device=device, compute_type="int8_float16")
            else:
                raise
        peak = None
        # Configure VAD presets based on audio_mode
        vad_filter = cfg.vad_filter
        vad_params = {}
        if cfg.audio_mode == "off" or cfg.use_demucs:
            # Demucs isolates clean vocals; disabling Silero VAD avoids clipping singing vibrato / ASMR whispers
            vad_filter = False
        elif cfg.audio_mode == "soft":
            vad_filter = True
            vad_params = dict(
                threshold=0.20,
                min_silence_duration_ms=400,
                speech_pad_ms=300,
            )
        elif cfg.audio_mode == "music":
            vad_filter = True
            vad_params = dict(
                threshold=cfg.vad_threshold if cfg.vad_threshold <= 0.35 else 0.25,
                min_silence_duration_ms=cfg.vad_min_silence_ms,
                speech_pad_ms=cfg.speech_pad_ms,
            )
        else:  # "speech"
            vad_filter = cfg.vad_filter
            vad_params = dict(
                threshold=0.50,
                min_silence_duration_ms=500,
                speech_pad_ms=250,
            )

        kwargs = dict(
            beam_size=cfg.beam_size,
            language=cfg.language,
            vad_filter=vad_filter,
            word_timestamps=cfg.word_timestamps,
            condition_on_previous_text=cfg.condition_on_previous_text,
            no_speech_threshold=cfg.no_speech_threshold,
        )
        if cfg.initial_prompt:
            kwargs["initial_prompt"] = cfg.initial_prompt
        if vad_filter and vad_params:
            kwargs["vad_parameters"] = vad_params

        audio_arr = _load_wav_float32(wav_path)
        sr = 16000
        total_sec = len(audio_arr) / sr
        segs: list[Segment] = []

        try:
            # Monolithic transcribe is default and most reliable (no artificial cuts at multiples of 25s)
            if not cfg.multilingual_chunking or cfg.language is not None or total_sec <= 30.0:
                pre_lang_prob: Optional[float] = None
                if cfg.language is None and not vad_filter and total_sec > 5.0:
                    d_lang, d_prob = _detect_language_from_speech(model, audio_arr, sr=sr)
                    if d_lang:
                        if cfg.language_whitelist and d_lang not in cfg.language_whitelist:
                            d_lang = cfg.language_whitelist[0]
                        if d_prob >= 0.45:
                            kwargs["language"] = d_lang
                            pre_lang_prob = d_prob

                seg_iter, info = model.transcribe(audio_arr, **kwargs)
                det_lang = kwargs.get("language") or info.language
                if cfg.language_whitelist and det_lang not in cfg.language_whitelist:
                    det_lang = cfg.language_whitelist[0]
                for s in seg_iter:
                    if should_cancel and should_cancel():
                        break
                    s_text = s.text.strip()
                    if s_text and not _is_hallucination(s_text):
                        segs.append(
                            Segment(
                                start=float(s.start),
                                end=float(s.end),
                                text=s_text,
                                language=det_lang,
                                words=_extract_word_timings(s) if cfg.word_timestamps else None,
                            )
                        )
                    if on_segment:
                        on_segment(float(s.end))
                detected_lang = det_lang
                lang_prob = pre_lang_prob if pre_lang_prob is not None else float(getattr(info, "language_probability", 0.0))
            else:
                # Dynamic multilingual chunking guided by VAD silence pauses (NOT rigid 25s intervals)
                try:
                    from faster_whisper.vad import get_speech_timestamps, VadOptions
                    v_opts = VadOptions(
                        threshold=vad_params.get("threshold", 0.35) if vad_params else 0.35,
                        min_silence_duration_ms=600,
                        speech_pad_ms=400,
                    )
                    speech_blocks = get_speech_timestamps(audio_arr, vad_options=v_opts, sampling_rate=sr)
                except Exception:
                    speech_blocks = []

                if not speech_blocks:
                    # Fallback to monolithic if VAD finds no distinct blocks
                    seg_iter, info = model.transcribe(audio_arr, **kwargs)
                    det_lang = info.language
                    if cfg.language_whitelist and det_lang not in cfg.language_whitelist:
                        det_lang = cfg.language_whitelist[0]
                    for s in seg_iter:
                        if should_cancel and should_cancel():
                            break
                        s_text = s.text.strip()
                        if s_text and not _is_hallucination(s_text):
                            segs.append(
                                Segment(
                                    start=float(s.start),
                                    end=float(s.end),
                                    text=s_text,
                                    language=det_lang,
                                    words=_extract_word_timings(s) if cfg.word_timestamps else None,
                                )
                            )
                    detected_lang, lang_prob = det_lang, float(getattr(info, "language_probability", 0.0))
                else:
                    # Group speech blocks into natural chunks (15s to 35s) at natural speech pauses
                    chunks: list[tuple[float, float]] = []
                    c_start = max(0.0, float(speech_blocks[0]["start"]) / sr - 0.5)
                    c_end = float(speech_blocks[0]["end"]) / sr + 0.5
                    for blk in speech_blocks[1:]:
                        b_s = float(blk["start"]) / sr
                        b_e = float(blk["end"]) / sr
                        if (b_e - c_start) > 30.0 or (b_s - c_end) > 1.2:
                            chunks.append((c_start, min(total_sec, c_end + 0.5)))
                            c_start = max(0.0, b_s - 0.5)
                        c_end = b_e
                    chunks.append((c_start, min(total_sec, c_end + 0.5)))

                    detected_langs: list[tuple[str, float]] = []
                    for c_start, c_end in chunks:
                        if should_cancel and should_cancel():
                            break
                        c_slice = audio_arr[int(c_start * sr) : int(c_end * sr)]
                        c_iter, c_info = model.transcribe(c_slice, **kwargs)
                        chunk_lang = c_info.language if c_info else None
                        if cfg.language_whitelist and chunk_lang and chunk_lang not in cfg.language_whitelist:
                            chunk_lang = cfg.language_whitelist[0]
                        if chunk_lang:
                            detected_langs.append((chunk_lang, float(getattr(c_info, "language_probability", 0.0))))
                        for s in c_iter:
                            if should_cancel and should_cancel():
                                break
                            s_text = s.text.strip()
                            if s_text and not _is_hallucination(s_text):
                                segs.append(Segment(
                                    start=round(c_start + float(s.start), 3),
                                    end=round(c_start + float(s.end), 3),
                                    text=s_text,
                                    language=chunk_lang,
                                    words=_extract_word_timings(s, offset_s=c_start) if cfg.word_timestamps else None,
                                ))
                        if on_segment:
                            on_segment(c_end)

                    if detected_langs:
                        from collections import Counter
                        counts = Counter([l[0] for l in detected_langs])
                        detected_lang = counts.most_common(1)[0][0]
                        lang_prob = max((p for l, p in detected_langs if l == detected_lang), default=0.5)
                    else:
                        detected_lang, lang_prob = "auto", 0.0

            if device == "cuda":
                # ctranslate2 allocates outside PyTorch, so torch.cuda counters read 0: ask the driver.
                used = _gpu_used_gb()
                peak = None if used is None or base_used is None else max(0.0, used - base_used)
            return AsrResult(
                segments=segs,
                language=detected_lang,
                language_probability=lang_prob,
                duration_s=total_sec,
                elapsed_s=time.time() - t0,
                peak_vram_gb=peak,
            )
        finally:
            del model
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
