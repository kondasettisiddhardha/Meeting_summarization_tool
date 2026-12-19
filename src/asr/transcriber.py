"""
ASR Module: Faster-Whisper (CTranslate2) Transcriber.
Replaces openai-whisper with faster-whisper using int8 (CPU) / float16 (CUDA),
physical CPU-core threading, cached model instances per size, Silero VAD filtering,
beam_size=2, multi-segment language detection, Hindi Devanagari prompting,
script-mismatch forced segment re-run, hallucination filtering, and segment-level progress.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
import unicodedata
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from faster_whisper import WhisperModel

from src.cancellation import CancelledError

logger = logging.getLogger("brevora.asr")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

HINDI_DEVANAGARI_PROMPT = (
    "यह हिंदी में एक मीटिंग की बातचीत है। कृपया केवल देवनागरी लिपि में स्पष्ट वाक्य लिखें।"
)

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "auto": "Auto-detect",
    "en": "English",
    "hi": "Hindi",
    "ur": "Urdu",
    "mr": "Marathi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ar": "Arabic",
    "ru": "Russian",
}

_EXPECTED_SCRIPT_BY_LANG: Dict[str, str] = {
    "hi": "Devanagari",
    "mr": "Devanagari",
    "ne": "Devanagari",
    "sa": "Devanagari",
    "ur": "Arabic",
    "ar": "Arabic",
    "fa": "Arabic",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "ru": "Cyrillic",
    "uk": "Cyrillic",
    "en": "Latin",
    "es": "Latin",
    "fr": "Latin",
    "de": "Latin",
    "pt": "Latin",
    "it": "Latin",
}

_THREADS_CONFIGURED = False
_THREADS_LOCK = threading.Lock()


def get_physical_cpu_cores() -> int:
    """Return the number of physical CPU cores (fallback to os.cpu_count())."""
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
        if cores and cores > 0:
            return int(cores)
    except Exception:
        pass
    return max(1, int(os.cpu_count() or 4))


def configure_cpu_threads() -> int:
    """Set torch.set_num_threads to physical CPU core count once and return it."""
    global _THREADS_CONFIGURED
    cores = get_physical_cpu_cores()
    with _THREADS_LOCK:
        if not _THREADS_CONFIGURED:
            try:
                torch.set_num_threads(cores)
            except Exception as exc:
                logger.warning("Failed to set torch num_threads=%d: %s", cores, exc)
            _THREADS_CONFIGURED = True
    return cores


def _classify_char_script(ch: str) -> Optional[str]:
    """Classify an alphabetic Unicode character into a broad script family."""
    if not ch.isalpha():
        return None
    cp = ord(ch)
    if 0x0900 <= cp <= 0x097F:
        return "Devanagari"
    if (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF):
        return "Arabic"
    if 0x0B80 <= cp <= 0x0BFF:
        return "Tamil"
    if 0x0C00 <= cp <= 0x0C7F:
        return "Telugu"
    if 0x0980 <= cp <= 0x09FF:
        return "Bengali"
    if (0x4E00 <= cp <= 0x9FFF) or (0x3040 <= cp <= 0x30FF):
        return "CJK"
    if 0xAC00 <= cp <= 0xD7AF:
        return "Hangul"
    if 0x0400 <= cp <= 0x04FF:
        return "Cyrillic"
    if 0x0E00 <= cp <= 0x0E7F:
        return "Thai"
    name = unicodedata.name(ch, "")
    if "LATIN" in name:
        return "Latin"
    return "Other"


def _segment_script_matches_language(text: str, target_lang: str) -> bool:
    """
    Check whether a segment's dominant Unicode script matches the target language's
    expected script (e.g., Devanagari for Hindi, Arabic for Urdu, Latin for English).
    """
    expected = _EXPECTED_SCRIPT_BY_LANG.get((target_lang or "").strip().lower())
    if not expected:
        return True

    scripts: Counter = Counter()
    for ch in text or "":
        sc = _classify_char_script(ch)
        if sc:
            scripts[sc] += 1

    total = sum(scripts.values())
    if total == 0:
        return True

    if expected != "Latin":
        if scripts.get(expected, 0) > 0:
            other_non_latin = sum(
                cnt for sc, cnt in scripts.items() if sc not in {expected, "Latin"}
            )
            return other_non_latin == 0
        return False

    non_latin_cnt = sum(cnt for sc, cnt in scripts.items() if sc != "Latin")
    return (non_latin_cnt / total) <= 0.3


def _is_hallucinated_or_mixed_segment(
    text: str,
    target_lang: str,
    avg_logprob: Optional[float] = None,
    no_speech_prob: Optional[float] = None,
    compression_ratio: Optional[float] = None,
) -> bool:
    """
    Detect low-confidence Whisper hallucinations or segments mixing unrelated Unicode scripts
    (e.g., Latin + CJK + Cyrillic in one segment).
    """
    clean = (text or "").strip()
    if not clean:
        return True

    if avg_logprob is not None and avg_logprob <= -1.8:
        return True
    if (
        no_speech_prob is not None
        and avg_logprob is not None
        and no_speech_prob >= 0.85
        and avg_logprob <= -1.0
    ):
        return True
    if compression_ratio is not None and compression_ratio > 2.8:
        return True

    scripts: Counter = Counter()
    for ch in clean:
        sc = _classify_char_script(ch)
        if sc:
            scripts[sc] += 1

    if not scripts:
        return False

    non_latin = {s for s in scripts if s != "Latin"}
    if len(scripts) >= 3:
        return True
    if len(non_latin) >= 2:
        return True

    lang = (target_lang or "").lower()
    foreign_junk_scripts = {"CJK", "Hangul", "Cyrillic", "Thai"}
    cjk_langs = {"zh", "ja", "ko"}
    cyrillic_langs = {"ru", "uk", "bg", "sr", "be"}
    if lang not in cjk_langs and ("CJK" in scripts or "Hangul" in scripts):
        return True
    if lang not in cyrillic_langs and "Cyrillic" in scripts:
        return True
    if lang != "th" and "Thai" in scripts:
        return True

    if "Latin" in scripts and (set(scripts.keys()) & foreign_junk_scripts):
        return True

    return False


_TOKEN_EDGE_PUNCT_RE = re.compile(r"^[.,!?;:।\"'()\[\]—–\-]+|[.,!?;:।\"'()\[\]—–\-]+$")


def _norm_loop_token(tok: str) -> str:
    return _TOKEN_EDGE_PUNCT_RE.sub("", tok.lower())


def collapse_repetition_loops(
    text: str,
    max_keep: int = 2,
    trigger_repeats: int = 4,
) -> Tuple[str, int]:
    """
    Collapse consecutive Whisper hallucination loops where the same word or short
    phrase (1-6 words) repeats more than 3 times in a row, keeping at most `max_keep` (2).
    Returns (cleaned_text, collapsed_loop_count).
    """
    words = (text or "").split()
    if len(words) < trigger_repeats:
        return (text or "").strip(), 0

    total_collapses = 0
    for gram_len in range(6, 0, -1):
        if len(words) < gram_len * trigger_repeats:
            continue
        out: List[str] = []
        i = 0
        while i < len(words):
            if i + gram_len * trigger_repeats <= len(words):
                base_gram = [_norm_loop_token(w) for w in words[i : i + gram_len]]
                if any(base_gram) and "[unclear]" not in base_gram:
                    rep_count = 1
                    j = i + gram_len
                    while j + gram_len <= len(words):
                        cand = [_norm_loop_token(w) for w in words[j : j + gram_len]]
                        if cand == base_gram:
                            rep_count += 1
                            j += gram_len
                        else:
                            break
                    if rep_count >= trigger_repeats:
                        out.extend(words[i : i + gram_len * max_keep])
                        i = j
                        total_collapses += 1
                        continue
            out.append(words[i])
            i += 1
        words = out

    return " ".join(words).strip(), total_collapses


def compute_transcript_quality(
    segments: List[Dict[str, Any]],
    mixed_script_count: int = 0,
    avg_logprobs: Optional[List[float]] = None,
    no_speech_probs: Optional[List[float]] = None,
    loop_collapses: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    """
    Compute transcript reliability indicators (unclear share, n-gram repetition ratio,
    average Whisper confidence, mixed-script share) and map to 'Good' | 'Fair' | 'Poor'.
    """
    total_segs = len(segments)
    if total_segs == 0:
        return "Poor", {
            "unclear_share": 1.0,
            "repetition_ratio": 0.0,
            "avg_logprob": None,
            "avg_no_speech_prob": None,
            "mixed_script_share": 0.0,
            "loop_collapses": loop_collapses,
            "total_segments": 0,
        }

    unclear_segs = sum(1 for s in segments if str(s.get("text") or "").strip() == "[unclear]")
    unclear_share = round(unclear_segs / total_segs, 3)
    mixed_script_share = round(mixed_script_count / total_segs, 3)

    spoken_tokens: List[str] = []
    for s in segments:
        txt = str(s.get("text") or "").strip()
        if not txt or txt == "[unclear]":
            continue
        for tok in txt.split():
            nt = _norm_loop_token(tok)
            if nt:
                spoken_tokens.append(nt)

    rep_2 = 0.0
    rep_3 = 0.0
    if len(spoken_tokens) >= 6:
        bigrams = [tuple(spoken_tokens[i : i + 2]) for i in range(len(spoken_tokens) - 1)]
        if bigrams:
            rep_2 = 1.0 - (len(set(bigrams)) / len(bigrams))
        trigrams = [tuple(spoken_tokens[i : i + 3]) for i in range(len(spoken_tokens) - 2)]
        if trigrams:
            rep_3 = 1.0 - (len(set(trigrams)) / len(trigrams))
    repetition_ratio = round(max(rep_2, rep_3), 3)

    lp_list = [float(x) for x in (avg_logprobs or []) if x is not None]
    ns_list = [float(x) for x in (no_speech_probs or []) if x is not None]
    avg_logprob = round(sum(lp_list) / len(lp_list), 3) if lp_list else None
    avg_no_speech_prob = round(sum(ns_list) / len(ns_list), 3) if ns_list else None

    if (
        unclear_share >= 0.25
        or repetition_ratio >= 0.30
        or mixed_script_share >= 0.20
        or loop_collapses >= 2
        or (avg_logprob is not None and avg_logprob <= -0.95)
        or (avg_no_speech_prob is not None and avg_no_speech_prob >= 0.60)
        or not spoken_tokens
    ):
        level = "Poor"
    elif (
        unclear_share >= 0.10
        or repetition_ratio >= 0.15
        or mixed_script_share >= 0.08
        or loop_collapses >= 1
        or (avg_logprob is not None and avg_logprob <= -0.65)
        or (avg_no_speech_prob is not None and avg_no_speech_prob >= 0.38)
    ):
        level = "Fair"
    else:
        level = "Good"

    return level, {
        "unclear_share": unclear_share,
        "repetition_ratio": repetition_ratio,
        "avg_logprob": avg_logprob,
        "avg_no_speech_prob": avg_no_speech_prob,
        "mixed_script_share": mixed_script_share,
        "loop_collapses": loop_collapses,
        "total_segments": total_segs,
    }


class WhisperTranscriber:
    """Wrapper around faster-whisper (CTranslate2) for fast multilingual meeting transcription."""

    _models: Dict[str, WhisperModel] = {}
    _models_lock = threading.Lock()

    def __init__(self, model_name: str = "base", device: Optional[str] = None):
        """
        Initialize the transcriber and reuse cached CTranslate2 models per model size.
        :param model_name: One of 'tiny', 'base', 'small', 'medium'.
        :param device: 'cpu' or 'cuda'. If None, auto-detected via torch.cuda.is_available().
        """
        self.cpu_threads = configure_cpu_threads()
        self.model_name = model_name
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.compute_type = "float16" if self.device == "cuda" else "int8"
        self.model_load_sec = 0.0
        self._load_model()

    def _load_model(self) -> None:
        """Load or fetch the cached faster-whisper WhisperModel for this size & device."""
        cache_key = f"{self.model_name}_{self.device}_{self.compute_type}"
        with WhisperTranscriber._models_lock:
            if cache_key not in WhisperTranscriber._models:
                t0 = time.perf_counter()
                logger.info(
                    "Loading faster-whisper model '%s' on device=%s compute_type=%s cpu_threads=%d...",
                    self.model_name,
                    self.device,
                    self.compute_type,
                    self.cpu_threads,
                )
                WhisperTranscriber._models[cache_key] = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads if self.device == "cpu" else 0,
                    num_workers=1,
                )
                self.model_load_sec = round(time.perf_counter() - t0, 3)
                logger.info(
                    "faster-whisper '%s' ready in %.2fs",
                    self.model_name,
                    self.model_load_sec,
                )
            else:
                self.model_load_sec = 0.0
        self.model = WhisperTranscriber._models[cache_key]

    @classmethod
    def preload(cls, model_name: str = "base") -> None:
        """Pre-warm the model cache at server startup cleanly."""
        cls(model_name=model_name)

    @staticmethod
    def format_timestamp(seconds: float) -> str:
        """Format seconds to MM:SS or HH:MM:SS."""
        secs = max(0, int(seconds))
        mins = secs // 60
        hours = mins // 60
        mins = mins % 60
        remaining_secs = secs % 60
        if hours > 0:
            return f"{hours:02d}:{mins:02d}:{remaining_secs:02d}"
        return f"{mins:02d}:{remaining_secs:02d}"

    @staticmethod
    def _trim_silence_vad(
        audio: np.ndarray,
        sample_rate: int = 16000,
        rms_threshold: float = 0.008,
        pad_sec: float = 0.25,
    ) -> Tuple[np.ndarray, float]:
        """
        Trim leading and trailing silence using RMS frame energy while preserving an exact
        time offset so segment timestamps still align with the original audio.
        """
        if len(audio) < sample_rate:
            return audio, 0.0

        frame_len = int(0.02 * sample_rate)
        n_frames = len(audio) // frame_len
        if n_frames <= 0:
            return audio, 0.0

        trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(trimmed**2, axis=1))
        active = np.where(rms >= rms_threshold)[0]
        if len(active) == 0:
            return audio, 0.0

        pad_frames = int((pad_sec * sample_rate) / frame_len)
        start_frame = max(0, int(active[0]) - pad_frames)
        end_frame = min(n_frames, int(active[-1]) + 1 + pad_frames)

        start_sample = start_frame * frame_len
        end_sample = min(len(audio), end_frame * frame_len)
        if end_sample - start_sample < int(0.5 * sample_rate):
            return audio, 0.0

        return audio[start_sample:end_sample], start_sample / float(sample_rate)

    @staticmethod
    def _load_audio_16k(audio_path: str, sample_rate: int = 16000) -> np.ndarray:
        """Decode audio into 16 kHz mono float32 PCM via ffmpeg (avoids PyAV 19 keyword incompatibility)."""
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-threads",
            "0",
            "-i",
            audio_path,
            "-f",
            "f32le",
            "-ac",
            "1",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(sample_rate),
            "-",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, check=True)
            return np.frombuffer(proc.stdout, dtype=np.float32).copy()
        except FileNotFoundError:
            from pydub import AudioSegment

            seg = AudioSegment.from_file(audio_path).set_channels(1).set_frame_rate(sample_rate)
            samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
            scale = float(1 << (8 * seg.sample_width - 1))
            return samples / scale
        except subprocess.CalledProcessError as exc:
            err_msg = exc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed to decode audio with ffmpeg: {err_msg}") from exc

    def _detect_language_majority(
        self, audio: np.ndarray, sample_rate: int = 16000, max_windows: int = 5
    ) -> Tuple[str, float]:
        """
        Detect language across multiple VAD-filtered segments using faster-whisper.
        """
        if len(audio) <= 0:
            return "en", 0.0

        try:
            lang, prob, _ = self.model.detect_language(
                audio=audio,
                vad_filter=True,
                language_detection_segments=max_windows,
            )
            chosen_lang = (lang or "en").strip().lower()
            confidence = round(min(1.0, max(0.0, float(prob or 0.0))), 3)
            logger.info(
                "Multi-segment language detection (up to %d windows) -> %s (confidence=%.3f)",
                max_windows,
                chosen_lang,
                confidence,
            )
            return chosen_lang, confidence
        except Exception as exc:
            logger.warning("faster-whisper detect_language fallback (%s); defaulting to 'en'", exc)
            return "en", 0.0

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        task: str = "transcribe",
        progress_callback: Optional[Callable[[float, float, int, float, float], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """
        Transcribe an audio or video file with faster-whisper (int8/float16), Silero VAD,
        beam_size=2, Devanagari prompting for Hindi, script-mismatch forced re-runs, and
        segment-by-segment progress reporting.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if cancel_check is not None:
            cancel_check()

        t_conv0 = time.perf_counter()
        raw_audio = self._load_audio_16k(audio_path, sample_rate=16000)
        trimmed_audio, trim_offset_sec = self._trim_silence_vad(raw_audio, sample_rate=16000)
        audio_conv_sec = round(time.perf_counter() - t_conv0, 3)

        if cancel_check is not None:
            cancel_check()

        total_audio_duration = round(len(raw_audio) / 16000.0, 2)
        trimmed_duration = max(0.1, len(trimmed_audio) / 16000.0)

        t_asr0 = time.perf_counter()
        is_auto = not language or language.strip().lower() in {"auto", "none", "auto-detect"}
        if is_auto:
            target_lang, lang_confidence = self._detect_language_majority(
                trimmed_audio, sample_rate=16000
            )
            detection_mode = "auto"
        else:
            target_lang = language.strip().lower()
            lang_confidence = 1.0
            detection_mode = "manual"

        transcribe_kwargs: Dict[str, Any] = {
            "language": target_lang,
            "task": task,
            "beam_size": 2,
            "best_of": 1,
            "vad_filter": True,
            "condition_on_previous_text": False,
            "temperature": (0.0, 0.4),
            "compression_ratio_threshold": 2.4,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
        }
        if target_lang == "hi":
            transcribe_kwargs["initial_prompt"] = HINDI_DEVANAGARI_PROMPT

        if cancel_check is not None:
            cancel_check()

        segments_gen, info = self.model.transcribe(trimmed_audio, **transcribe_kwargs)
        eff_total_dur = max(0.1, float(getattr(info, "duration", 0.0) or trimmed_duration))

        segments_data: List[Dict[str, Any]] = []
        timestamped_lines: List[str] = []
        clean_texts: List[str] = []
        avg_logprobs: List[float] = []
        no_speech_probs: List[float] = []
        mixed_script_count = 0
        total_loop_collapses = 0

        for idx, seg in enumerate(segments_gen):
            if cancel_check is not None:
                cancel_check()
            seg_start_raw = float(seg.start)
            seg_end_raw = float(seg.end)
            seg_start = seg_start_raw + trim_offset_sec
            seg_end = seg_end_raw + trim_offset_sec
            start_ts = self.format_timestamp(seg_start)
            end_ts = self.format_timestamp(seg_end)
            raw_seg_text = str(seg.text or "").strip()
            seg_avg_logprob = getattr(seg, "avg_logprob", None)
            seg_no_speech = getattr(seg, "no_speech_prob", None)
            seg_compression = getattr(seg, "compression_ratio", None)

            # Re-run segment on in-memory audio slice with forced language if output script disagrees
            if (
                raw_seg_text
                and (seg_end_raw - seg_start_raw) >= 0.4
                and not _segment_script_matches_language(raw_seg_text, target_lang)
            ):
                s_idx = max(0, int(seg_start_raw * 16000))
                e_idx = min(len(trimmed_audio), int(seg_end_raw * 16000))
                if e_idx - s_idx >= 6400:
                    try:
                        seg_opts = dict(transcribe_kwargs)
                        seg_opts["language"] = target_lang
                        seg_opts["vad_filter"] = False
                        seg_opts["temperature"] = 0.0
                        if target_lang == "hi":
                            seg_opts["initial_prompt"] = HINDI_DEVANAGARI_PROMPT
                        re_gen, _ = self.model.transcribe(trimmed_audio[s_idx:e_idx], **seg_opts)
                        re_list = list(re_gen)
                        re_text = " ".join(str(rs.text or "").strip() for rs in re_list).strip()
                        if re_text:
                            raw_seg_text = re_text
                        if re_list:
                            seg_avg_logprob = getattr(re_list[0], "avg_logprob", seg_avg_logprob)
                            seg_no_speech = getattr(re_list[0], "no_speech_prob", seg_no_speech)
                            seg_compression = getattr(re_list[0], "compression_ratio", seg_compression)
                    except CancelledError:
                        raise
                    except Exception as seg_exc:
                        logger.warning("Forced segment re-transcription failed: %s", seg_exc)

            if seg_avg_logprob is not None:
                avg_logprobs.append(float(seg_avg_logprob))
            if seg_no_speech is not None:
                no_speech_probs.append(float(seg_no_speech))

            raw_seg_text, seg_loops = collapse_repetition_loops(raw_seg_text)
            total_loop_collapses += seg_loops

            script_mismatch_persists = (
                bool(raw_seg_text)
                and not _segment_script_matches_language(raw_seg_text, target_lang)
            )
            if script_mismatch_persists:
                mixed_script_count += 1
            else:
                scripts_seen = {
                    sc for ch in raw_seg_text if (sc := _classify_char_script(ch)) is not None
                }
                if len({s for s in scripts_seen if s != "Latin"}) >= 2 or len(scripts_seen) >= 3:
                    mixed_script_count += 1

            if script_mismatch_persists or _is_hallucinated_or_mixed_segment(
                raw_seg_text,
                target_lang=target_lang,
                avg_logprob=seg_avg_logprob,
                no_speech_prob=seg_no_speech,
                compression_ratio=seg_compression,
            ):
                final_seg_text = "[unclear]"
            else:
                final_seg_text = raw_seg_text

            segments_data.append(
                {
                    "id": idx,
                    "start": round(seg_start, 3),
                    "end": round(seg_end, 3),
                    "start_str": start_ts,
                    "end_str": end_ts,
                    "text": final_seg_text,
                    "avg_logprob": round(float(seg_avg_logprob), 3) if seg_avg_logprob is not None else None,
                    "no_speech_prob": round(float(seg_no_speech), 3) if seg_no_speech is not None else None,
                }
            )
            timestamped_lines.append(f"[{start_ts} -> {end_ts}] {final_seg_text}")
            if final_seg_text:
                clean_texts.append(final_seg_text)

            if progress_callback is not None:
                frac = min(1.0, max(0.0, seg_end_raw / eff_total_dur))
                elapsed_now = time.perf_counter() - t_asr0
                try:
                    progress_callback(
                        frac,
                        elapsed_now,
                        len(segments_data),
                        min(total_audio_duration, seg_end),
                        total_audio_duration,
                    )
                except CancelledError:
                    raise
                except Exception:
                    pass
            if cancel_check is not None:
                cancel_check()

        joined_text, cross_loops = collapse_repetition_loops(" ".join(clean_texts).strip())
        joined_text = re.sub(r"(?:\[unclear\]\s*){2,}", "[unclear] ", joined_text).strip()
        total_loop_collapses += cross_loops
        quality_level, quality_metrics = compute_transcript_quality(
            segments_data,
            mixed_script_count=mixed_script_count,
            avg_logprobs=avg_logprobs,
            no_speech_probs=no_speech_probs,
            loop_collapses=total_loop_collapses,
        )

        elapsed = round(time.perf_counter() - t_asr0, 2)
        final_duration = (
            max(total_audio_duration, segments_data[-1]["end"])
            if segments_data
            else total_audio_duration
        )
        logger.info(
            "Transcription complete: device=%s compute_type=%s audio_conv=%.2fs transcribe=%.2fs segments=%d lang=%s quality=%s",
            self.device,
            self.compute_type,
            audio_conv_sec,
            elapsed,
            len(segments_data),
            target_lang,
            quality_level,
        )

        return {
            "text": joined_text,
            "timestamped_text": "\n".join(timestamped_lines),
            "segments": segments_data,
            "language": target_lang,
            "language_confidence": lang_confidence,
            "detection_mode": detection_mode,
            "quality_level": quality_level,
            "quality_metrics": quality_metrics,
            "duration": final_duration,
            "transcription_time_sec": elapsed,
            "audio_conversion_sec": audio_conv_sec,
            "model_load_sec": self.model_load_sec,
            "device": self.device,
            "compute_type": self.compute_type,
            "cuda_used": self.device == "cuda",
        }
