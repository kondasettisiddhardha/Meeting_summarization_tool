"""
Speaker Diarization module powered by pyannote/speaker-diarization-3.1.
Prepares 16 kHz mono WAV audio, supports Auto-detect (min_speakers=1, max_speakers=6)
or manual speaker count override, runs embedding-based speaker merging on Auto-detect,
and outputs neutral chronological labels (Speaker 1, Speaker 2, ...).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
import types
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.signal
import soundfile as sf
import torch
import torchaudio
from pydub import AudioSegment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.asr.transcriber import configure_cpu_threads
from src.cancellation import CancelledError
from src.config import (
    DIARIZATION_MAX_SPEAKERS,
    DIARIZATION_MIN_SPEAKERS,
    DIARIZATION_MIN_TALK_PCT,
    DIARIZATION_MIN_TALK_SEC,
    DIARIZATION_SIMILARITY_THRESHOLD,
    TEMP_DIR,
)

logger = logging.getLogger("brevora.diarizer")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.DEBUG)
logger.propagate = False


def _ensure_pyannote_compat() -> None:
    """Apply runtime compatibility shims for pyannote.audio 3.1 on NumPy 2 / torchaudio 2.11+."""
    if not hasattr(np, "NaN"):
        np.NaN = np.nan
    if not hasattr(np, "NAN"):
        np.NAN = np.nan
    if not hasattr(np, "float_"):
        np.float_ = np.float64

    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda *a, **kw: None
    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda: "soundfile"
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]

    class _AudioMetaData:
        def __init__(
            self,
            sample_rate: int = 16000,
            num_frames: int = 0,
            num_channels: int = 1,
            bits_per_sample: int = 16,
            encoding: str = "PCM_S",
        ):
            self.sample_rate = sample_rate
            self.num_frames = num_frames
            self.num_channels = num_channels
            self.bits_per_sample = bits_per_sample
            self.encoding = encoding

    if "torchaudio.backend" not in sys.modules:
        tb = types.ModuleType("torchaudio.backend")
        tbc = types.ModuleType("torchaudio.backend.common")
        tbc.AudioMetaData = getattr(torchaudio, "AudioMetaData", _AudioMetaData)
        tb.common = tbc
        sys.modules["torchaudio.backend"] = tb
        sys.modules["torchaudio.backend.common"] = tbc
    if not hasattr(torchaudio, "AudioMetaData"):
        torchaudio.AudioMetaData = _AudioMetaData

    try:
        import speechbrain.utils.importutils as sb_imp

        if not getattr(sb_imp.LazyModule, "_brevora_patched", False):
            orig_lazy = sb_imp.LazyModule.__getattr__

            def _safe_lazy_getattr(self_mod: Any, attr: str) -> Any:
                if attr in ("__file__", "__path__", "__spec__", "__loader__", "__package__"):
                    raise AttributeError(attr)
                return orig_lazy(self_mod, attr)

            sb_imp.LazyModule.__getattr__ = _safe_lazy_getattr
            sb_imp.LazyModule._brevora_patched = True
    except Exception:
        pass

    import huggingface_hub
    import huggingface_hub.file_download

    if not getattr(huggingface_hub.hf_hub_download, "_brevora_patched", False):
        orig_dl = huggingface_hub.hf_hub_download

        def _compat_dl(*args: Any, **kwargs: Any) -> str:
            if "use_auth_token" in kwargs:
                kwargs.setdefault("token", kwargs.pop("use_auth_token"))
            repo_id = args[0] if len(args) > 0 else kwargs.get("repo_id")
            filename = args[1] if len(args) > 1 else kwargs.get("filename")
            if repo_id and filename:
                cached = huggingface_hub.try_to_load_from_cache(repo_id, filename)
                if isinstance(cached, str) and os.path.exists(cached):
                    return cached
            return orig_dl(*args, **kwargs)

        _compat_dl._brevora_patched = True
        huggingface_hub.hf_hub_download = _compat_dl
        huggingface_hub.file_download.hf_hub_download = _compat_dl
        try:
            import pyannote.audio.core.model as pm
            import pyannote.audio.core.pipeline as pp

            pp.hf_hub_download = _compat_dl
            pm.hf_hub_download = _compat_dl
        except Exception:
            pass

    if not getattr(torch.load, "_brevora_patched", False):
        orig_torch_load = torch.load

        def _compat_torch_load(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("weights_only") is None:
                kwargs["weights_only"] = False
            return orig_torch_load(*args, **kwargs)

        _compat_torch_load._brevora_patched = True
        torch.load = _compat_torch_load


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-8 else arr


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = _l2_normalize(vec_a)
    b = _l2_normalize(vec_b)
    if float(np.linalg.norm(a)) < 1e-8 or float(np.linalg.norm(b)) < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


class SpeakerDiarizer:
    """
    Speaker diarizer using pyannote/speaker-diarization-3.1 with 16 kHz mono WAV prep,
    Auto-detect bounds (min_speakers=1, max_speakers=6), embedding-based post-merge,
    and neutral chronological labels (Speaker 1, Speaker 2, ...).
    """

    PITCH_GENDER_THRESHOLD_HZ = 152.0
    _pyannote_pipeline: Any = None
    _pipeline_lock = threading.Lock()

    def __init__(self, target_sample_rate: int = 16000):
        self.sample_rate = target_sample_rate
        configure_cpu_threads()

    @classmethod
    def _get_pyannote_pipeline(cls) -> Any:
        """Load and reuse the cached pyannote/speaker-diarization-3.1 pipeline (GPU if available)."""
        with cls._pipeline_lock:
            if cls._pyannote_pipeline is not None:
                return cls._pyannote_pipeline

            configure_cpu_threads()
            _ensure_pyannote_compat()
            from pyannote.audio import Pipeline

            t0 = time.perf_counter()
            hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
            kwargs = {"use_auth_token": hf_token} if hf_token else {}
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                **kwargs,
            )
            if torch.cuda.is_available():
                try:
                    pipeline.to(torch.device("cuda"))
                    logger.info("Moved pyannote pipeline to CUDA GPU.")
                except Exception as exc:
                    logger.warning("Failed to move pyannote to CUDA (%s); using CPU.", exc)
            cls._pyannote_pipeline = pipeline
            logger.info("pyannote pipeline loaded in %.2fs", time.perf_counter() - t0)
            return cls._pyannote_pipeline

    @classmethod
    def preload(cls) -> None:
        """Pre-warm the pyannote diarization pipeline once at server startup."""
        cls._get_pyannote_pipeline()

    def prepare_wav_16k_mono(self, audio_path: str) -> Tuple[str, bool]:
        """
        Convert any input audio file into a 16 kHz mono 16-bit PCM WAV file.
        Returns (wav_path, is_temporary_file).
        """
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        out_wav = str(TEMP_DIR / f"diar16k_{uuid.uuid4().hex[:10]}.wav")

        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-ar",
                    str(self.sample_rate),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    out_wav,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if Path(out_wav).exists() and Path(out_wav).stat().st_size > 44:
                return out_wav, True
        except Exception:
            pass

        # Fallback via pydub if ffmpeg subprocess fails
        sound = AudioSegment.from_file(str(audio_path))
        sound = sound.set_frame_rate(self.sample_rate).set_channels(1).set_sample_width(2)
        sound.export(out_wav, format="wav")
        return out_wav, True

    def load_audio_numpy(self, audio_path: str) -> np.ndarray:
        """Load audio and return mono float32 numpy array at target sample rate."""
        try:
            data, sr = sf.read(audio_path, dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if sr != self.sample_rate:
                num_samples = max(1, int(len(data) * self.sample_rate / sr))
                data = scipy.signal.resample(data, num_samples)
            return data.astype(np.float32)
        except Exception:
            sound = AudioSegment.from_file(audio_path)
            sound = sound.set_frame_rate(self.sample_rate).set_channels(1)
            samples = np.array(sound.get_array_of_samples(), dtype=np.float32)
            max_val = float(2 ** (8 * sound.sample_width - 1))
            return (samples / max_val).astype(np.float32)

    def extract_autocorr_pitch(
        self, sig: np.ndarray, fmin: float = 65.0, fmax: float = 350.0
    ) -> List[float]:
        """Calculate F0 pitch via normalized autocorrelation (utility helper)."""
        win_len = int(0.035 * self.sample_rate)
        hop_len = int(0.015 * self.sample_rate)
        min_lag = int(self.sample_rate / fmax)
        max_lag = int(self.sample_rate / fmin)

        pitches = []
        for i in range(0, len(sig) - win_len, hop_len):
            frame = sig[i : i + win_len]
            frame = frame - np.mean(frame)
            energy = float(np.sum(frame**2))
            if energy < 1e-4:
                continue
            corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
            if len(corr) > max_lag:
                lag_region = corr[min_lag:max_lag]
                if len(lag_region) > 0:
                    peak_lag = min_lag + int(np.argmax(lag_region))
                    if corr[0] > 0 and (corr[peak_lag] / corr[0]) > 0.32:
                        f0 = self.sample_rate / peak_lag
                        if fmin <= f0 <= fmax:
                            pitches.append(float(f0))
        return pitches

    def estimate_pitch_and_gender(self, audio_data: Any) -> Tuple[str, float]:
        """Standalone pitch & acoustic label helper retained for backward-compatible unit tests."""
        if isinstance(audio_data, torch.Tensor):
            sig = audio_data.squeeze(0).cpu().numpy()
        else:
            sig = np.asarray(audio_data)
        pitches = self.extract_autocorr_pitch(sig)
        med_pitch = float(np.median(pitches)) if pitches else 140.0
        gender = "F" if med_pitch >= self.PITCH_GENDER_THRESHOLD_HZ else "M"
        return gender, round(med_pitch, 1)

    @staticmethod
    def _compute_speaker_embeddings(
        pipeline: Any,
        waveform: torch.Tensor,
        sample_rate: int,
        turns_by_speaker: Dict[str, List[Tuple[float, float]]],
        pipeline_centroids: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute L2-normalized embedding vector per speaker reusing pyannote's embedding model."""
        from pyannote.audio import Inference
        from pyannote.core import Segment

        embed_model = getattr(getattr(pipeline, "_embedding", None), "model_", None)
        inf = Inference(embed_model, window="whole") if embed_model is not None else None
        audio_dict = {"waveform": waveform, "sample_rate": sample_rate}

        embeddings: Dict[str, np.ndarray] = {}
        for spk, segs in turns_by_speaker.items():
            vecs: List[np.ndarray] = []
            weights: List[float] = []
            if inf is not None:
                for start, end in segs:
                    dur = end - start
                    if dur < 0.3:
                        continue
                    try:
                        v = inf.crop(audio_dict, Segment(start, end))
                        if v is not None and not np.isnan(v).any():
                            vecs.append(_l2_normalize(v))
                            weights.append(dur)
                    except Exception:
                        continue

            if vecs:
                weighted = np.average(vecs, axis=0, weights=weights)
                embeddings[spk] = _l2_normalize(weighted)
            elif pipeline_centroids and spk in pipeline_centroids:
                embeddings[spk] = _l2_normalize(pipeline_centroids[spk])
            else:
                embeddings[spk] = np.zeros(256, dtype=np.float32)

        return embeddings

    @staticmethod
    def _merge_speakers_auto(
        turns: List[Tuple[float, float, str]],
        embeddings: Dict[str, np.ndarray],
        min_talk_pct: float = DIARIZATION_MIN_TALK_PCT,
        min_talk_sec: float = DIARIZATION_MIN_TALK_SEC,
        similarity_threshold: float = DIARIZATION_SIMILARITY_THRESHOLD,
    ) -> Tuple[List[Tuple[float, float, str]], Dict[str, float]]:
        """
        Merge minor speakers (<10% total talk time or <3s) into most similar speaker,
        then merge speaker pairs whose embedding cosine similarity exceeds threshold.
        """
        speaker_turns: Dict[str, List[Tuple[float, float]]] = {}
        for start, end, spk in turns:
            speaker_turns.setdefault(spk, []).append((start, end))

        talk_sec: Dict[str, float] = {
            spk: sum(max(0.0, e - s) for s, e in segs) for spk, segs in speaker_turns.items()
        }
        active_embs: Dict[str, np.ndarray] = {
            spk: _l2_normalize(embeddings.get(spk, np.zeros(256, dtype=np.float32)))
            for spk in talk_sec
        }
        mapping: Dict[str, str] = {spk: spk for spk in talk_sec}

        def _log_pairwise(tag: str) -> None:
            names = sorted(talk_sec.keys())
            sims = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    sim = _cosine_similarity(active_embs[names[i]], active_embs[names[j]])
                    sims.append(f"cos({names[i]}, {names[j]})={sim:.4f}")
            logger.debug(
                "[%s] Similarity matrix (%s): %s",
                tag,
                len(names),
                ", ".join(sims) if sims else "none (single speaker)",
            )

        total_talk = sum(talk_sec.values()) or 1.0
        before_desc = ", ".join(
            f"{spk}: {sec:.2f}s ({(sec / total_talk) * 100:.1f}%)"
            for spk, sec in sorted(talk_sec.items(), key=lambda x: x[1], reverse=True)
        )
        logger.debug("Speakers BEFORE merge (%d): %s", len(talk_sec), before_desc)
        _log_pairwise("BEFORE")

        def _absorb(src: str, dst: str, reason: str, sim_score: float) -> None:
            src_w = max(talk_sec[src], 1e-4)
            dst_w = max(talk_sec[dst], 1e-4)
            merged_vec = (active_embs[dst] * dst_w + active_embs[src] * src_w) / (src_w + dst_w)
            active_embs[dst] = _l2_normalize(merged_vec)
            talk_sec[dst] += talk_sec[src]
            del talk_sec[src]
            del active_embs[src]
            for k, v in list(mapping.items()):
                if v == src:
                    mapping[k] = dst
            logger.debug(
                "Merged %s -> %s (%s, cos_sim=%.4f, new_talk=%.2fs)",
                src,
                dst,
                reason,
                sim_score,
                talk_sec[dst],
            )

        # Step 3b: Merge speakers with < min_talk_pct OR < min_talk_sec into most similar speaker
        while len(talk_sec) > 1:
            curr_total = sum(talk_sec.values()) or 1.0
            minor_candidates = [
                (sec, spk)
                for spk, sec in talk_sec.items()
                if sec < min_talk_sec or (sec / curr_total) < min_talk_pct
            ]
            if not minor_candidates:
                break
            minor_candidates.sort(key=lambda x: x[0])
            small_sec, small_spk = minor_candidates[0]
            small_pct = (small_sec / curr_total) * 100.0
            others = [s for s in talk_sec if s != small_spk]
            best_target = max(
                others,
                key=lambda o: (_cosine_similarity(active_embs[small_spk], active_embs[o]), talk_sec[o]),
            )
            best_sim = _cosine_similarity(active_embs[small_spk], active_embs[best_target])
            _absorb(
                small_spk,
                best_target,
                f"low talk time {small_sec:.2f}s / {small_pct:.1f}%",
                best_sim,
            )

        # Step 3c: Merge speaker pairs whose cosine similarity exceeds configurable threshold
        while len(talk_sec) > 1:
            names = sorted(talk_sec.keys())
            best_pair: Optional[Tuple[str, str, float]] = None
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    sim = _cosine_similarity(active_embs[names[i]], active_embs[names[j]])
                    if best_pair is None or sim > best_pair[2]:
                        best_pair = (names[i], names[j], sim)

            if best_pair is None or best_pair[2] <= similarity_threshold:
                break

            s_a, s_b, sim = best_pair
            keep, drop = (s_a, s_b) if talk_sec[s_a] >= talk_sec[s_b] else (s_b, s_a)
            _absorb(
                drop,
                keep,
                f"similarity {sim:.4f} > threshold {similarity_threshold:.2f}",
                sim,
            )

        if len(talk_sec) > 1:
            _log_pairwise("AFTER")

        merged_turns = [(s, e, mapping[spk]) for s, e, spk in turns]
        return merged_turns, talk_sec

    @staticmethod
    def _assign_and_consolidate_segments(
        whisper_segments: List[Dict[str, Any]],
        turns: List[Tuple[float, float, str]],
    ) -> Dict[str, Any]:
        """
        Assign merged speaker turns to Whisper segments using neutral labels (Speaker 1, Speaker 2, ...),
        merge consecutive segments by the same speaker, and build consistent stats/dialogue outputs.
        """
        # Map each Whisper segment to the speaker with greatest overlap (or nearest turn midpoint)
        raw_assigned: List[Tuple[Dict[str, Any], str]] = []
        for seg in whisper_segments:
            s_start = float(seg.get("start", 0.0))
            s_end = float(seg.get("end", s_start))
            overlaps: Dict[str, float] = {}
            for t_start, t_end, spk in turns:
                ov = max(0.0, min(s_end, t_end) - max(s_start, t_start))
                if ov > 0.0:
                    overlaps[spk] = overlaps.get(spk, 0.0) + ov

            if overlaps:
                chosen = max(overlaps.items(), key=lambda x: x[1])[0]
            elif turns:
                mid = (s_start + s_end) / 2.0
                chosen = min(turns, key=lambda t: abs(((t[0] + t[1]) / 2.0) - mid))[2]
            else:
                chosen = "SPEAKER_00"
            raw_assigned.append((seg, chosen))

        # Order unique speakers chronologically and assign neutral Speaker 1, Speaker 2, ... labels
        raw_to_neutral: Dict[str, str] = {}
        next_idx = 1
        for _, raw_spk in raw_assigned:
            if raw_spk not in raw_to_neutral:
                raw_to_neutral[raw_spk] = f"Speaker {next_idx}"
                next_idx += 1

        # Merge consecutive segments belonging to the same speaker
        merged_segments: List[Dict[str, Any]] = []
        for seg, raw_spk in raw_assigned:
            neutral_label = raw_to_neutral[raw_spk]
            seg_text = str(seg.get("text", "")).strip()
            s_start = float(seg.get("start", 0.0))
            s_end = float(seg.get("end", s_start))
            start_str = seg.get("start_str", f"{s_start:.1f}s")
            end_str = seg.get("end_str", f"{s_end:.1f}s")

            if merged_segments and merged_segments[-1]["speaker"] == neutral_label:
                prev = merged_segments[-1]
                prev["end"] = max(float(prev["end"]), s_end)
                prev["end_str"] = end_str
                if seg_text:
                    prev["text"] = f"{prev['text']} {seg_text}".strip()
            else:
                entry = dict(seg)
                entry.pop("gender", None)
                entry.pop("pitch_hz", None)
                entry["id"] = len(merged_segments)
                entry["speaker"] = neutral_label
                entry["start"] = s_start
                entry["end"] = s_end
                entry["start_str"] = start_str
                entry["end_str"] = end_str
                entry["text"] = seg_text
                merged_segments.append(entry)

        # Build consistent speaker_info directly from final merged segments
        speaker_info: Dict[str, Dict[str, Any]] = {}
        total_seg_dur = sum(
            max(0.0, float(s["end"]) - float(s["start"])) for s in merged_segments
        ) or 1.0

        for seg in merged_segments:
            lbl = seg["speaker"]
            dur = max(0.0, float(seg["end"]) - float(seg["start"]))
            if lbl not in speaker_info:
                speaker_info[lbl] = {
                    "label": lbl,
                    "first_spoke_sec": float(seg["start"]),
                    "talk_time_sec": 0.0,
                    "talk_time_pct": 0.0,
                    "utterance_count": 0,
                }
            speaker_info[lbl]["talk_time_sec"] += dur
            speaker_info[lbl]["utterance_count"] += 1

        for lbl, info in speaker_info.items():
            info["talk_time_sec"] = round(info["talk_time_sec"], 2)
            info["talk_time_pct"] = round((info["talk_time_sec"] / total_seg_dur) * 100.0, 1)

        after_desc = ", ".join(
            f"{lbl}: {info['talk_time_sec']:.2f}s ({info['talk_time_pct']:.1f}%, {info['utterance_count']} turns)"
            for lbl, info in speaker_info.items()
        )
        logger.debug("Speakers AFTER merge (%d): %s", len(speaker_info), after_desc)

        formatted_lines = [
            f"[{s['start_str']} -> {s['end_str']}] {s['speaker']}: {s['text']}"
            for s in merged_segments
        ]
        dialogue_lines = [f"{s['speaker']}: {s['text']}" for s in merged_segments]

        return {
            "segments": merged_segments,
            "speakers": speaker_info,
            "formatted_transcript": "\n".join(formatted_lines),
            "dialogue_text": "\n".join(dialogue_lines),
            "total_speakers": len(speaker_info),
        }

    def _acoustic_fallback_diarize(
        self,
        wav_path: str,
        whisper_segments: List[Dict[str, Any]],
        num_speakers: Optional[int],
    ) -> Dict[str, Any]:
        """Lightweight acoustic fallback when pyannote pipeline is unavailable."""
        audio_data = self.load_audio_numpy(wav_path)
        total_samples = len(audio_data)
        from torchaudio import transforms as T

        mfcc_transform = T.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=20,
            melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40, "center": False},
        )
        delta_transform = T.ComputeDeltas()

        feats = []
        for seg in whisper_segments:
            s = max(0, int(seg["start"] * self.sample_rate))
            e = min(total_samples, int(seg["end"] * self.sample_rate))
            chunk = audio_data[s:e]
            chunk_t = torch.from_numpy(chunk).unsqueeze(0).float()
            if chunk_t.shape[-1] < 400:
                chunk_t = torch.nn.functional.pad(chunk_t, (0, 400 - chunk_t.shape[-1]))
            with torch.no_grad():
                mfcc = mfcc_transform(chunk_t)
                deltas = delta_transform(mfcc)
                vec = np.concatenate(
                    [
                        torch.mean(mfcc, dim=-1).squeeze(0).cpu().numpy(),
                        torch.std(mfcc, dim=-1).squeeze(0).cpu().numpy(),
                        torch.mean(deltas, dim=-1).squeeze(0).cpu().numpy(),
                    ]
                )
            feats.append(np.nan_to_num(vec, nan=0.0))

        norm_feats = StandardScaler().fit_transform(np.array(feats))
        n_segs = len(whisper_segments)
        if num_speakers is not None and num_speakers >= 1:
            k = min(int(num_speakers), n_segs)
        elif n_segs >= 4:
            best_k, best_score = 2, -1.0
            for cand in range(2, min(DIARIZATION_MAX_SPEAKERS, n_segs - 1) + 1):
                lbls = KMeans(n_clusters=cand, random_state=42, n_init=15).fit_predict(norm_feats)
                if len(set(lbls)) > 1:
                    sc = silhouette_score(norm_feats, lbls)
                    if sc > best_score:
                        best_k, best_score = cand, sc
            k = best_k
        else:
            k = 1

        if k >= 2:
            labels = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(norm_feats)
        else:
            labels = np.zeros(n_segs, dtype=int)

        turns = [
            (float(seg["start"]), float(seg["end"]), f"SPEAKER_{int(labels[i]):02d}")
            for i, seg in enumerate(whisper_segments)
        ]
        return self._assign_and_consolidate_segments(whisper_segments, turns)

    @staticmethod
    def single_speaker_diarize(
        whisper_segments: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Fast path when only 1 speaker is selected: skip diarization and label Speaker 1."""
        if not whisper_segments:
            return {
                "segments": [],
                "speakers": {},
                "formatted_transcript": "",
                "dialogue_text": "",
                "total_speakers": 0,
            }
        turns = [
            (float(seg.get("start", 0.0)), float(seg.get("end", 0.0)), "SPEAKER_00")
            for seg in whisper_segments
        ]
        return SpeakerDiarizer._assign_and_consolidate_segments(whisper_segments, turns)

    def extract_speaker_turns(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """
        Run 16 kHz mono conversion and pyannote speaker clustering independently of Whisper
        segments so diarization can execute in parallel with transcription.
        """
        if cancel_check:
            cancel_check()

        auto_detect = num_speakers is None or int(num_speakers) < 1
        t_prep0 = time.perf_counter()
        temp_wav, is_temp = self.prepare_wav_16k_mono(audio_path)
        prep_sec = round(time.perf_counter() - t_prep0, 3)

        if cancel_check:
            try:
                cancel_check()
            except CancelledError:
                if is_temp and temp_wav and os.path.exists(temp_wav):
                    try:
                        os.remove(temp_wav)
                    except OSError:
                        pass
                raise

        t_py0 = time.perf_counter()
        try:
            pipeline = self._get_pyannote_pipeline()
            if cancel_check:
                cancel_check()

            data, sr = sf.read(temp_wav, dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            waveform = torch.from_numpy(data).unsqueeze(0)
            audio_input = {"waveform": waveform, "sample_rate": sr}

            def _pyannote_hook(*args: Any, **kwargs: Any) -> None:
                if cancel_check:
                    cancel_check()

            hook_kw = {"hook": _pyannote_hook} if cancel_check else {}

            if auto_detect:
                logger.debug(
                    "Running pyannote diarization in Auto-detect mode (min_speakers=%d, max_speakers=%d)",
                    DIARIZATION_MIN_SPEAKERS,
                    DIARIZATION_MAX_SPEAKERS,
                )
                out = pipeline(
                    audio_input,
                    min_speakers=DIARIZATION_MIN_SPEAKERS,
                    max_speakers=DIARIZATION_MAX_SPEAKERS,
                    return_embeddings=True,
                    **hook_kw,
                )
            else:
                fixed_n = int(num_speakers)
                logger.debug(
                    "Running pyannote diarization in Manual override mode (num_speakers=%d)",
                    fixed_n,
                )
                out = pipeline(
                    audio_input,
                    num_speakers=fixed_n,
                    return_embeddings=True,
                    **hook_kw,
                )

            if cancel_check:
                cancel_check()

            if isinstance(out, tuple) and len(out) == 2:
                diarization, raw_embs = out
                raw_labels = list(diarization.labels())
                centroid_map = {
                    lbl: raw_embs[idx]
                    for idx, lbl in enumerate(raw_labels)
                    if idx < len(raw_embs)
                }
            else:
                diarization = out
                centroid_map = {}

            turns: List[Tuple[float, float, str]] = [
                (float(turn.start), float(turn.end), str(spk))
                for turn, _, spk in diarization.itertracks(yield_label=True)
            ]

            if not turns:
                logger.debug("pyannote returned no turns; falling back to acoustic clustering.")
                return {
                    "turns": None,
                    "temp_wav": temp_wav,
                    "is_temp": is_temp,
                    "audio_prep_sec": prep_sec,
                    "pyannote_sec": round(time.perf_counter() - t_py0, 3),
                }

            if auto_detect:
                turns_by_speaker: Dict[str, List[Tuple[float, float]]] = {}
                for s, e, spk in turns:
                    turns_by_speaker.setdefault(spk, []).append((s, e))

                spk_embeddings = self._compute_speaker_embeddings(
                    pipeline, waveform, sr, turns_by_speaker, centroid_map
                )
                if cancel_check:
                    cancel_check()
                turns, _ = self._merge_speakers_auto(turns, spk_embeddings)
            else:
                raw_totals: Dict[str, float] = {}
                for s, e, spk in turns:
                    raw_totals[spk] = raw_totals.get(spk, 0.0) + max(0.0, e - s)
                logger.debug("Manual override raw speakers: %s", raw_totals)

            return {
                "turns": turns,
                "temp_wav": temp_wav,
                "is_temp": is_temp,
                "audio_prep_sec": prep_sec,
                "pyannote_sec": round(time.perf_counter() - t_py0, 3),
            }
        except CancelledError:
            if is_temp and temp_wav and os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass
            raise
        except Exception as exc:
            logger.warning("pyannote diarization unavailable (%s); using acoustic fallback.", exc)
            return {
                "turns": None,
                "temp_wav": temp_wav,
                "is_temp": is_temp,
                "audio_prep_sec": prep_sec,
                "pyannote_sec": round(time.perf_counter() - t_py0, 3),
            }

    def assign_turns_to_segments(
        self,
        whisper_segments: List[Dict[str, Any]],
        turns_state: Dict[str, Any],
        num_speakers: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """Assign pre-extracted turns (or acoustic fallback) onto Whisper segments and cleanup WAV."""
        temp_wav = turns_state.get("temp_wav")
        is_temp = bool(turns_state.get("is_temp"))
        try:
            if cancel_check:
                cancel_check()
            if not whisper_segments:
                return {
                    "segments": [],
                    "speakers": {},
                    "formatted_transcript": "",
                    "dialogue_text": "",
                    "total_speakers": 0,
                }
            turns = turns_state.get("turns")
            if turns:
                return self._assign_and_consolidate_segments(whisper_segments, turns)
            return self._acoustic_fallback_diarize(temp_wav, whisper_segments, num_speakers)
        finally:
            if is_temp and temp_wav and os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass

    def diarize(
        self,
        audio_path: str,
        whisper_segments: List[Dict[str, Any]],
        num_speakers: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """
        Run speaker diarization on audio_path aligned to whisper_segments.
        - num_speakers == 1: skips diarization and assigns Speaker 1 immediately.
        - Auto-detect (num_speakers is None): uses min_speakers=1, max_speakers=6 and
          applies embedding-based merging + consecutive segment consolidation.
        - Manual override (num_speakers >= 2): passes fixed num_speakers cleanly.
        """
        if cancel_check:
            cancel_check()
        if not whisper_segments:
            return {
                "segments": [],
                "speakers": {},
                "formatted_transcript": "",
                "dialogue_text": "",
                "total_speakers": 0,
            }

        if num_speakers is not None and int(num_speakers) == 1:
            logger.debug("Single speaker selected (num_speakers=1); skipping diarization.")
            return self.single_speaker_diarize(whisper_segments)

        turns_state = self.extract_speaker_turns(
            audio_path, num_speakers=num_speakers, cancel_check=cancel_check
        )
        return self.assign_turns_to_segments(
            whisper_segments, turns_state, num_speakers=num_speakers, cancel_check=cancel_check
        )
