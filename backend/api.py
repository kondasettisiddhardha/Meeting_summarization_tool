"""
Thin FastAPI wrapper around the existing Brevora ASR, diarization, NLP, and export modules.
Provides async job-based audio upload, status polling, SQLite meeting history, and PDF/DOCX export.
"""
from __future__ import annotations

import gc
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Ensure project root is importable
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Load environment variables from .env without hard-coding secrets
load_dotenv(BASE_DIR / ".env")

from backend.db import (
    delete_meeting,
    get_meeting,
    init_db,
    list_meetings,
    save_meeting,
    update_meeting_comparison,
    update_speaker_names,
)
from src.asr.diarizer import SpeakerDiarizer
from src.asr.transcriber import WhisperTranscriber, configure_cpu_threads
from src.cancellation import (
    CancelledError,
    cancel_all_jobs,
    check_cancelled,
    register_job,
    request_cancel,
    unregister_job,
)
from src.config import (
    AUDIO_DIR,
    DEFAULT_WHISPER_MODEL,
    EXPORT_DIR,
    SUPPORTED_AUDIO_EXTENSIONS,
    TEMP_DIR,
)

try:
    import psutil
except ImportError:  # pragma: no cover - optional fallback
    psutil = None

logger = logging.getLogger("brevora.api")
from src.evaluation.metrics import count_transcript_words, evaluate_comparison_entries
from src.export.report_generator import MeetingReportGenerator
from src.nlp.summarizer import (
    LOW_QUALITY_WARNING_MSG,
    METHOD_LABELS,
    NEUTRAL_LOW_QUALITY_TITLE,
    NOT_AVAILABLE_MSG,
    VALID_METHODS,
    FriendlyRateLimitError,
    resolve_method_for_language,
    summarize,
    summarize_with_groq,
)
from src.rag.store import (
    answer_question,
    delete_meeting_chunks,
    get_index_stats,
    index_meeting,
    index_unindexed_meetings,
)

# Keep alias for existing tests
_summarize_with_groq = summarize_with_groq


class ReferenceSummaryPayload(BaseModel):
    reference_summary: Optional[str] = None


class AskQuestionPayload(BaseModel):
    question: str
    meeting_id: Optional[str] = None


class RetranscribePayload(BaseModel):
    language: str
    whisper_model: Optional[str] = None
    output_language: Optional[str] = None
    summarization_method: Optional[str] = None


class SpeakerNamesPayload(BaseModel):
    speaker_names: Dict[str, str]

app = FastAPI(
    title="Brevora Meeting Summarizer API",
    description="Thin FastAPI layer wrapping Whisper, acoustic diarization, NLP summarization, and report export.",
    version="1.0.0",
)

# Enable CORS for React + Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
    ],
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thread-safe in-memory job tracker
_JOBS_LOCK = threading.Lock()
JOBS: Dict[str, Dict[str, Any]] = {}


def _preload_models_background() -> None:
    """Warm default Whisper and pyannote caches once at startup without blocking HTTP boot."""
    t0 = time.perf_counter()
    try:
        threads = configure_cpu_threads()
        logger.info("Preloading models in background (cpu_threads=%d)...", threads)
        WhisperTranscriber.preload(DEFAULT_WHISPER_MODEL)
        SpeakerDiarizer.preload()
        logger.info("Background model preload finished in %.2fs.", time.perf_counter() - t0)
    except Exception as exc:
        logger.warning("Background model preload skipped/incomplete: %s", exc)


@app.on_event("startup")
def on_startup() -> None:
    """Initialize SQLite tables, runtime directories, CPU threads, and model caches."""
    init_db()
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    configure_cpu_threads()
    if os.environ.get("BREVORA_PRELOAD_MODELS", "1") == "1" and "unittest" not in sys.modules:
        threading.Thread(target=_preload_models_background, daemon=True, name="brevora-preload").start()


@app.on_event("shutdown")
def on_shutdown() -> None:
    """Signal all running background jobs to stop cleanly on server shutdown."""
    cancel_all_jobs()


def _remove_file_with_retry(
    path: Optional[Path],
    retries: int = 5,
    delay_sec: float = 0.15,
) -> None:
    """Delete a file with brief retries for transient Windows file locks."""
    if path is None:
        return
    target = Path(path)
    for attempt in range(retries):
        try:
            if target.exists():
                target.unlink()
            return
        except PermissionError:
            if attempt + 1 < retries:
                time.sleep(delay_sec)
        except OSError:
            return


def _cleanup_job_temp_files(
    job_id: str,
    audio_path: Optional[Path] = None,
    keep_source_audio: bool = False,
) -> None:
    """Remove temporary job audio artifacts in temp/ safely."""
    if not keep_source_audio and audio_path is not None:
        _remove_file_with_retry(audio_path)
    try:
        for leftover in TEMP_DIR.glob(f"{job_id}_*"):
            if leftover.is_file():
                _remove_file_with_retry(leftover)
    except OSError:
        pass


def _update_job(job_id: str, **fields: Any) -> None:
    """Thread-safe update for background job state without overwriting active cancellation state."""
    terminal_statuses = {"cancelled", "done", "failed"}
    with _JOBS_LOCK:
        if job_id in JOBS:
            if (
                JOBS[job_id].get("status") == "cancelling"
                and fields.get("status") not in terminal_statuses
            ):
                filtered = {
                    k: v
                    for k, v in fields.items()
                    if k not in {"status", "stage_label", "stage_detail", "eta_seconds"}
                }
                if filtered:
                    JOBS[job_id].update(filtered)
            else:
                JOBS[job_id].update(fields)


def _compute_speaker_talk_time(
    segments: List[Dict[str, Any]], speaker_info: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Aggregate talk duration and percentages per speaker for Recharts visualization."""
    totals: Dict[str, float] = {}
    counts: Dict[str, int] = {}

    for seg in segments:
        spk = seg.get("speaker") or "Speaker 1"
        dur = max(0.0, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
        totals[spk] = totals.get(spk, 0.0) + dur
        counts[spk] = counts.get(spk, 0) + 1

    grand_total = sum(totals.values()) or 1.0
    stats: List[Dict[str, Any]] = []
    for spk, sec in sorted(totals.items(), key=lambda x: x[1], reverse=True):
        stats.append(
            {
                "speaker": spk,
                "seconds": round(sec, 2),
                "percentage": round((sec / grand_total) * 100.0, 1),
                "utterances": counts.get(spk, 0),
            }
        )
    return stats


def _run_all_methods_comparison(
    source_text: str,
    primary_result: Dict[str, Any],
    transcript_word_count: Optional[int] = None,
    reference_summary: Optional[str] = None,
    language: str = "auto",
    output_language: str = "same",
    job_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all applicable summarization methods on the same transcript and capture metrics."""
    comparison: Dict[str, Any] = {}
    primary_method = primary_result.get("used_method") or primary_result.get("method")
    clean_lang = (language or "en").strip().lower()
    is_non_english = clean_lang not in {"", "auto", "en"}
    cancel_fn = (lambda: check_cancelled(job_id)) if job_id else None

    for m in ("llm", "bart", "mt5", "extractive"):
        if cancel_fn:
            cancel_fn()
        if m == "bart" and is_non_english:
            comparison[m] = {
                "method": m,
                "label": METHOD_LABELS[m],
                "skipped": True,
                "error": None,
                "note": f"Skipped for {clean_lang.upper()} audio (BART is English-only).",
                "overview": "",
                "key_points": [],
                "decisions": [],
                "action_items": [],
                "decisions_available": False,
                "action_items_available": False,
                "processing_time_sec": 0.0,
            }
            continue

        if m == primary_method:
            res = primary_result
        else:
            try:
                res = summarize(
                    source_text,
                    method=m,
                    language=language,
                    output_language=output_language,
                    job_id=job_id,
                    cancel_check=cancel_fn,
                )
            except CancelledError:
                raise
            except Exception as exc:
                comparison[m] = {
                    "method": m,
                    "label": METHOD_LABELS[m],
                    "error": str(exc),
                    "processing_time_sec": 0.0,
                }
                continue

        if cancel_fn:
            cancel_fn()

        comparison[m] = {
            "method": m,
            "label": METHOD_LABELS[m],
            "engine": res.get("engine"),
            "overview": res.get("overview", ""),
            "key_points": res.get("key_points", []),
            "decisions": res.get("decisions", []),
            "action_items": res.get("action_items", []),
            "decisions_available": res.get("decisions_available", True),
            "action_items_available": res.get("action_items_available", True),
            "processing_time_sec": res.get("processing_time_sec", 0.0),
            "note": res.get("note"),
        }

    base_words = transcript_word_count or count_transcript_words(source_text)
    return evaluate_comparison_entries(
        comparison,
        transcript_word_count=base_words,
        reference_summary=reference_summary,
    ) or comparison


def _ensure_comparison_metrics(meeting: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure comparison entries include word count, compression ratio, and optional ROUGE."""
    comparison = meeting.get("comparison")
    if not comparison:
        return meeting

    needs_metrics = any(
        isinstance(v, dict)
        and not v.get("error")
        and ("compression_ratio" not in v or "summary_word_count" not in v)
        for v in comparison.values()
    )
    if needs_metrics:
        stats = meeting.get("stats") or {}
        base_words = int(stats.get("word_count") or 0) or count_transcript_words(
            meeting.get("raw_transcript", "")
        )
        meeting["comparison"] = evaluate_comparison_entries(
            comparison,
            transcript_word_count=base_words,
            reference_summary=meeting.get("reference_summary"),
        )
    return meeting


def _build_export_comparison_rows(meeting: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Order comparison metrics rows cleanly for PDF/DOCX export."""
    comparison = meeting.get("comparison")
    if not comparison:
        return None
    rows: List[Dict[str, Any]] = []
    seen = set()
    for key in ("llm", "bart", "mt5", "extractive"):
        if key in comparison and isinstance(comparison[key], dict):
            rows.append(comparison[key])
            seen.add(key)
    for key, val in comparison.items():
        if key not in seen and isinstance(val, dict):
            rows.append(val)
    return rows or None


def _process_meeting_job(
    job_id: str,
    audio_path: Path,
    original_filename: str,
    whisper_model: str,
    num_speakers: Optional[int],
    language: Optional[str],
    custom_title: Optional[str],
    summarization_method: str,
    compare_all: bool,
    reference_summary: Optional[str] = None,
    output_language: str = "same",
    existing_meeting_id: Optional[str] = None,
    keep_source_audio: bool = False,
) -> None:
    """Background worker orchestrating faster-whisper -> Diarization -> Summarization -> SQLite."""
    pipeline_t0 = time.perf_counter()
    diar_executor: Optional[ThreadPoolExecutor] = None
    diar_future = None
    cancel_fn = lambda: check_cancelled(job_id)
    created_new_meeting_id: Optional[str] = None
    created_persistent_audio: Optional[Path] = None
    try:
        cancel_fn()
        clean_lang = (
            None
            if not language or language.lower() in {"auto", "auto-detect", "none"}
            else language.strip()
        )
        avail_gb = (
            psutil.virtual_memory().available / (1024**3)
            if psutil is not None
            else None
        )
        run_parallel = (num_speakers != 1) and (avail_gb is None or avail_gb >= 1.5)

        transcriber = WhisperTranscriber(model_name=whisper_model)
        diarizer = None if num_speakers == 1 else SpeakerDiarizer()

        mode_hint = (
            "single speaker (diarization skipped)"
            if num_speakers == 1
            else ("parallel diarization" if run_parallel else "sequential diarization")
        )
        _update_job(
            job_id,
            status="transcribing",
            progress=12,
            stage_label=f"Transcribing audio ({whisper_model}, {mode_hint})...",
            stage_detail="Preparing audio & loading cached model...",
            eta_seconds=None,
        )

        # Launch pyannote speaker extraction concurrently with faster-whisper when RAM allows
        if run_parallel and diarizer is not None:
            diar_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="diarizer")
            diar_future = diar_executor.submit(
                diarizer.extract_speaker_turns,
                str(audio_path),
                num_speakers,
                cancel_fn,
            )

        last_pct = 12

        def _on_asr_progress(
            frac: float,
            elapsed_now: float,
            seg_count: int,
            cur_sec: float,
            total_dur: float,
        ) -> None:
            nonlocal last_pct
            cancel_fn()
            clamped = max(0.0, min(1.0, float(frac)))
            # When parallel or single-speaker, transcription occupies 12%..68%; otherwise 12%..48%
            top_pct = 68 if (run_parallel or num_speakers == 1) else 48
            pct = max(last_pct, min(top_pct, int(round(12 + clamped * (top_pct - 12)))))
            last_pct = pct

            eta_sec: Optional[int] = None
            if clamped >= 0.04 and elapsed_now >= 0.8:
                rem_asr = elapsed_now * (1.0 - clamped) / clamped
                extra_sec = 4.0 if (run_parallel or num_speakers == 1) else (rem_asr * 0.7 + 4.0)
                eta_sec = max(1, int(round(rem_asr + extra_sec)))

            pct_int = int(round(clamped * 100))
            detail = (
                f"{cur_sec:.0f}s / {total_dur:.0f}s audio · {seg_count} segments"
                if total_dur > 0
                else f"{seg_count} segments decoded"
            )
            _update_job(
                job_id,
                status="transcribing",
                progress=pct,
                stage_label=f"Transcribing audio ({pct_int}% · {mode_hint})...",
                stage_detail=detail,
                eta_seconds=eta_sec,
            )

        # Stage 1: Transcribing with faster-whisper (CTranslate2)
        asr_res = transcriber.transcribe_file(
            str(audio_path),
            language=clean_lang,
            progress_callback=_on_asr_progress,
            cancel_check=cancel_fn,
        )
        cancel_fn()

        whisper_segments = asr_res.get("segments", [])
        raw_text = asr_res.get("text", "").strip()
        duration_sec = float(asr_res.get("duration", 0.0))
        detected_lang = asr_res.get("language", clean_lang or "en")
        lang_confidence = float(asr_res.get("language_confidence", 1.0))
        detection_mode = asr_res.get("detection_mode", "manual" if clean_lang else "auto_majority")
        quality_level = asr_res.get("quality_level", "Good")
        quality_metrics = asr_res.get("quality_metrics")

        audio_conv_sec = round(float(asr_res.get("audio_conversion_sec", 0.0)), 2)
        model_load_sec = round(float(asr_res.get("model_load_sec", 0.0)), 2)
        transcribe_sec = round(float(asr_res.get("transcription_time_sec", 0.0)), 2)
        cuda_used = bool(asr_res.get("cuda_used", False))

        # Resolve summarization method against detected language (never switch silently)
        requested_method = (summarization_method or "llm").strip().lower()
        effective_method, method_auto_note = resolve_method_for_language(
            requested_method, detected_lang
        )
        routing_msg = (
            f"[METHOD] job={job_id} lang={detected_lang} requested={requested_method} "
            f"used={effective_method} switched={requested_method != effective_method}"
        )
        logger.info(routing_msg)
        print(routing_msg, flush=True)
        _update_job(
            job_id,
            requested_method=requested_method,
            used_method=effective_method,
            summarization_method=effective_method,
            method_switch_reason=method_auto_note,
        )

        # Stage 2: Speaker Diarization (skip if 1 speaker, await parallel future if launched)
        diar_t0 = time.perf_counter()
        diar_sec = 0.0
        if whisper_segments:
            if num_speakers == 1:
                _update_job(
                    job_id,
                    status="diarizing",
                    progress=70,
                    detected_language=detected_lang,
                    language_confidence=lang_confidence,
                    detection_mode=detection_mode,
                    summarization_method=effective_method,
                    stage_label="Single speaker selected — skipping speaker diarization",
                    stage_detail=f"{len(whisper_segments)} transcript segments assigned to Speaker 1",
                    eta_seconds=4,
                )
                diar_res = SpeakerDiarizer.single_speaker_diarize(whisper_segments)
                diar_sec = round(time.perf_counter() - diar_t0, 2)
            elif diar_future is not None:
                _update_job(
                    job_id,
                    status="diarizing",
                    progress=max(last_pct, 65),
                    detected_language=detected_lang,
                    language_confidence=lang_confidence,
                    detection_mode=detection_mode,
                    summarization_method=effective_method,
                    stage_label=f"Finalizing speaker labels (language: {detected_lang.upper()} · {round(lang_confidence * 100)}%)...",
                    stage_detail="Aligning parallel speaker diarization with transcript...",
                    eta_seconds=4,
                )
                turns_state = diar_future.result()
                cancel_fn()
                diar_wait_sec = time.perf_counter() - diar_t0
                diar_extract_sec = float(turns_state.get("pyannote_sec", 0.0)) + float(
                    turns_state.get("audio_prep_sec", 0.0)
                )
                diar_res = diarizer.assign_turns_to_segments(
                    whisper_segments,
                    turns_state,
                    num_speakers=num_speakers,
                    cancel_check=cancel_fn,
                )
                diar_sec = round(max(diar_extract_sec, diar_wait_sec), 2)
            else:
                _update_job(
                    job_id,
                    status="diarizing",
                    progress=52,
                    detected_language=detected_lang,
                    language_confidence=lang_confidence,
                    detection_mode=detection_mode,
                    summarization_method=effective_method,
                    stage_label=f"Identifying speakers (language: {detected_lang.upper()} · {round(lang_confidence * 100)}%)...",
                    stage_detail="Running sequential pyannote diarization...",
                    eta_seconds=max(5, int(round(duration_sec * 0.5 + 4))),
                )
                diar_res = diarizer.diarize(
                    str(audio_path),
                    whisper_segments,
                    num_speakers=num_speakers,
                    cancel_check=cancel_fn,
                )
                diar_sec = round(time.perf_counter() - diar_t0, 2)

            diarized_segments = diar_res.get("segments", [])
            for seg in diarized_segments:
                if seg.get("text"):
                    seg["text"] = re.sub(
                        r"(?:\[unclear\]\s*){2,}", "[unclear] ", str(seg["text"])
                    ).strip()
            speaker_info = diar_res.get("speakers", {})
            dialogue_text = diar_res.get("dialogue_text", "") or raw_text
            dialogue_text = re.sub(
                r"(?:\[unclear\]\s*){2,}", "[unclear] ", dialogue_text
            ).strip()
        else:
            if diar_future is not None:
                try:
                    diar_future.cancel()
                except Exception:
                    pass
            diarized_segments = []
            speaker_info = {}
            dialogue_text = raw_text

        cancel_fn()
        speaker_talk_time = _compute_speaker_talk_time(diarized_segments, speaker_info)
        speaker_count = len(speaker_talk_time) if diarized_segments else 0
        word_count = len(raw_text.split()) if raw_text else 0

        # Stage 3: Summarization via unified summarize(transcript, method, language, output_language)
        method_label = METHOD_LABELS.get(effective_method, effective_method)
        _update_job(
            job_id,
            status="summarizing",
            progress=76,
            stage_label=(
                f"Summarizing with {method_label} & comparing all methods..."
                if compare_all
                else f"Generating summary using {method_label}..."
            ),
            stage_detail="Synthesizing overview, decisions, and action items...",
            eta_seconds=6 if compare_all else 4,
        )
        sum_t0 = time.perf_counter()
        source_text = dialogue_text.strip() or raw_text.strip()
        sum_res = summarize(
            source_text,
            method=effective_method,
            language=detected_lang,
            output_language=output_language,
            quality_level=quality_level,
            quality_metrics=quality_metrics,
            job_id=job_id,
            cancel_check=cancel_fn,
        )
        sum_sec = round(time.perf_counter() - sum_t0, 2)
        cancel_fn()

        quality_warning = (
            LOW_QUALITY_WARNING_MSG
            if quality_level == "Poor"
            else sum_res.get("quality_warning")
        )
        summary = {
            "overview": sum_res.get("overview", ""),
            "key_points": sum_res.get("key_points", []),
            "decisions": sum_res.get("decisions", []),
            "decisions_available": sum_res.get("decisions_available", True),
            "action_items_available": sum_res.get("action_items_available", True),
            "processing_time_sec": sum_res.get("processing_time_sec", 0.0),
            "note": method_auto_note or sum_res.get("note"),
            "quality_warning": quality_warning,
        }
        action_items = sum_res.get("action_items", [])
        engine_used = sum_res.get("engine", effective_method)
        llm_title = sum_res.get("title")
        if (quality_level == "Poor" or sum_res.get("is_non_meeting")) and not (custom_title or "").strip():
            llm_title = NEUTRAL_LOW_QUALITY_TITLE

        comparison = (
            _run_all_methods_comparison(
                source_text,
                sum_res,
                transcript_word_count=word_count or count_transcript_words(source_text),
                reference_summary=reference_summary,
                language=detected_lang,
                output_language=output_language,
                job_id=job_id,
            )
            if compare_all
            else None
        )
        cancel_fn()

        # Build clean meeting title
        fallback_title = (
            Path(original_filename)
            .stem.replace("_", " ")
            .replace("-", " ")
            .strip()
            .title()
            or "Meeting Summary"
        )
        final_title = (custom_title or "").strip() or llm_title or fallback_title

        meeting_id = existing_meeting_id or uuid.uuid4().hex[:12]
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        ext = Path(original_filename).suffix.lower() or audio_path.suffix.lower() or ".wav"
        persistent_audio_path = AUDIO_DIR / f"{meeting_id}{ext}"
        if audio_path.exists() and audio_path.resolve() != persistent_audio_path.resolve():
            shutil.copy2(audio_path, persistent_audio_path)
            if not existing_meeting_id:
                created_persistent_audio = persistent_audio_path
        cancel_fn()

        record = {
            "id": meeting_id,
            "title": final_title,
            "filename": original_filename,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "duration": round(duration_sec, 2),
            "language": detected_lang,
            "language_confidence": round(lang_confidence, 4),
            "detection_mode": detection_mode,
            "output_language": output_language,
            "audio_path": str(persistent_audio_path) if persistent_audio_path.exists() else None,
            "whisper_model": whisper_model,
            "summarization_method": effective_method,
            "requested_method": requested_method,
            "used_method": effective_method,
            "summarizer_engine": engine_used,
            "quality_level": quality_level,
            "quality_metrics": quality_metrics,
            "speaker_count": speaker_count,
            "word_count": word_count,
            "segment_count": len(diarized_segments),
            "summary": summary,
            "action_items": action_items,
            "segments": diarized_segments,
            "speaker_talk_time": speaker_talk_time,
            "comparison": comparison,
            "reference_summary": (reference_summary or "").strip() or None,
            "raw_transcript": dialogue_text or raw_text,
        }
        save_meeting(record)
        if not existing_meeting_id:
            created_new_meeting_id = meeting_id
        cancel_fn()
        try:
            index_meeting(record, force=True)
        except Exception:
            pass
        cancel_fn()

        total_sec = round(time.perf_counter() - pipeline_t0, 2)
        timings = {
            "audio_conversion_sec": audio_conv_sec,
            "model_load_sec": model_load_sec,
            "transcription_sec": transcribe_sec,
            "diarization_sec": diar_sec,
            "summarization_sec": sum_sec,
            "total_sec": total_sec,
            "cuda_used": cuda_used,
            "parallel_diarization": run_parallel,
            "diarization_skipped": num_speakers == 1,
        }
        msg = (
            f"[TIMINGS] job={job_id} model={whisper_model} cuda={cuda_used} parallel={run_parallel} "
            f"conv={audio_conv_sec}s load={model_load_sec}s asr={transcribe_sec}s "
            f"diar={diar_sec}s sum={sum_sec}s total={total_sec}s"
        )
        logger.info(msg)
        print(msg, flush=True)

        _update_job(
            job_id,
            status="done",
            progress=100,
            stage_label="Processing complete",
            stage_detail=f"Completed in {total_sec:.1f}s",
            eta_seconds=0,
            timings=timings,
            quality_level=quality_level,
            meeting_id=meeting_id,
            detected_language=detected_lang,
            language_confidence=lang_confidence,
            detection_mode=detection_mode,
            error=None,
        )
    except CancelledError:
        logger.info("[CANCELLED] job=%s cooperatively stopped.", job_id)
        if diar_future is not None:
            try:
                diar_future.cancel()
            except Exception:
                pass
            try:
                diar_future.result(timeout=15)
            except Exception:
                pass
        if diar_executor is not None:
            try:
                diar_executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            diar_executor = None

        if created_new_meeting_id:
            try:
                delete_meeting(created_new_meeting_id)
            except Exception:
                pass
            try:
                delete_meeting_chunks(created_new_meeting_id)
            except Exception:
                pass
        if created_persistent_audio is not None:
            _remove_file_with_retry(created_persistent_audio)
        _cleanup_job_temp_files(job_id, audio_path=audio_path, keep_source_audio=keep_source_audio)

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        _update_job(
            job_id,
            status="cancelled",
            progress=0,
            stage_label="Processing stopped",
            stage_detail=None,
            message="Processing cancelled by user.",
            eta_seconds=None,
            error=None,
        )
    except FriendlyRateLimitError as exc:
        _update_job(
            job_id,
            status="failed",
            progress=100,
            stage_label="Rate limit reached",
            stage_detail=None,
            eta_seconds=None,
            error=str(exc),
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            progress=100,
            stage_label="Processing failed",
            stage_detail=None,
            eta_seconds=None,
            error=str(exc),
        )
    finally:
        unregister_job(job_id)
        if diar_executor is not None:
            try:
                diar_executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
        _cleanup_job_temp_files(job_id, audio_path=audio_path, keep_source_audio=keep_source_audio)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Health check endpoint."""
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    return {
        "status": "ok",
        "groq_configured": bool(os.environ.get("GROQ_API_KEY", "").strip()),
        "hf_configured": bool(os.environ.get("HF_TOKEN", "").strip()),
        "cuda_available": cuda_ok,
        "device": "cuda" if cuda_ok else "cpu",
    }


@app.post("/api/upload")
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    whisper_model: str = Form("base"),
    num_speakers: Optional[str] = Form(None),
    language: Optional[str] = Form("auto"),
    title: Optional[str] = Form(None),
    summarization_method: str = Form("llm"),
    output_language: str = Form("same"),
    compare_all: bool = Form(False),
    reference_summary: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Accept audio upload and settings, enqueue background pipeline, and return job_id."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio filename provided.")

    ext = Path(file.filename).suffix.lower()
    allowed_exts = set(SUPPORTED_AUDIO_EXTENSIONS) | {".mp3", ".wav", ".m4a"}
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(allowed_exts))}",
        )

    allowed_models = {"tiny", "base", "small", "medium"}
    selected_model = whisper_model.strip().lower()
    if selected_model not in allowed_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported Whisper model '{whisper_model}'. Choose from tiny, base, small, medium.",
        )

    selected_method = (summarization_method or "llm").strip().lower()
    if selected_method not in VALID_METHODS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported summarization_method '{summarization_method}'. Choose from: {', '.join(sorted(VALID_METHODS))}.",
        )

    selected_output_lang = (output_language or "same").strip().lower()
    if selected_output_lang not in {"same", "en"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported output_language. Choose 'same' or 'en'.",
        )

    parsed_speakers: Optional[int] = None
    if num_speakers is not None and str(num_speakers).strip().lower() not in {"", "auto", "none", "0"}:
        try:
            parsed_speakers = int(str(num_speakers).strip())
            if parsed_speakers < 1 or parsed_speakers > 10:
                raise ValueError("Speaker count out of range")
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="num_speakers must be 'auto' or an integer between 1 and 10.",
            ) from exc

    job_id = uuid.uuid4().hex[:12]
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).name)
    saved_path = TEMP_DIR / f"{job_id}_{safe_name}"

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    with open(saved_path, "wb") as f:
        f.write(contents)

    logger.info(
        "[UPLOAD] job=%s file=%s model=%s lang=%s requested_method=%s compare_all=%s",
        job_id,
        file.filename,
        selected_model,
        language,
        selected_method,
        bool(compare_all),
    )

    register_job(job_id)
    with _JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "transcribing",
            "progress": 5,
            "stage_label": "Queued for faster-whisper transcription...",
            "stage_detail": None,
            "eta_seconds": None,
            "timings": None,
            "summarization_method": selected_method,
            "requested_method": selected_method,
            "used_method": selected_method,
            "method_switch_reason": None,
            "output_language": selected_output_lang,
            "detected_language": None,
            "language_confidence": None,
            "detection_mode": None,
            "compare_all": bool(compare_all),
            "meeting_id": None,
            "message": None,
            "error": None,
        }

    background_tasks.add_task(
        _process_meeting_job,
        job_id,
        saved_path,
        file.filename,
        selected_model,
        parsed_speakers,
        language,
        title,
        selected_method,
        bool(compare_all),
        reference_summary,
        selected_output_lang,
    )

    return {
        "job_id": job_id,
        "status": "transcribing",
        "progress": 5,
        "summarization_method": selected_method,
        "output_language": selected_output_lang,
        "compare_all": bool(compare_all),
    }


@app.post("/api/meetings/{meeting_id}/retranscribe")
async def retranscribe_meeting(
    meeting_id: str,
    payload: RetranscribePayload,
    background_tasks: BackgroundTasks,
) -> Dict[str, Any]:
    """Re-run Whisper + diarization + summarization on an existing meeting with a corrected language."""
    meeting = get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    audio_str = meeting.get("audio_path")
    if not audio_str or not Path(audio_str).exists():
        raise HTTPException(
            status_code=400,
            detail="Original audio file is no longer available for this older meeting. Please re-upload it with the desired language.",
        )

    target_lang = (payload.language or "").strip().lower()
    if not target_lang:
        raise HTTPException(status_code=400, detail="Target language cannot be empty.")

    selected_model = (payload.whisper_model or meeting.get("whisper_model") or "small").strip().lower()
    if target_lang not in {"auto", "en"} and selected_model in {"tiny", "base"}:
        # Upgrade tiny/base to small on manual re-run if user asks for non-English accuracy
        selected_model = payload.whisper_model or selected_model

    selected_output_lang = (payload.output_language or meeting.get("output_language") or "same").strip().lower()
    if selected_output_lang not in {"same", "en"}:
        selected_output_lang = "same"

    requested_method = (payload.summarization_method or meeting.get("summarization_method") or "llm").strip().lower()
    if requested_method not in VALID_METHODS:
        requested_method = "llm"
    selected_method, switch_note = resolve_method_for_language(requested_method, target_lang)

    job_id = uuid.uuid4().hex[:12]
    register_job(job_id)
    with _JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "transcribing",
            "progress": 5,
            "stage_label": f"Re-transcribing in {target_lang.upper()}...",
            "stage_detail": None,
            "eta_seconds": None,
            "timings": None,
            "summarization_method": selected_method,
            "requested_method": requested_method,
            "used_method": selected_method,
            "method_switch_reason": switch_note,
            "output_language": selected_output_lang,
            "detected_language": target_lang,
            "language_confidence": None,
            "detection_mode": "manual",
            "compare_all": False,
            "meeting_id": meeting_id,
            "message": None,
            "error": None,
        }

    stats = meeting.get("stats") or {}
    existing_spk_count = int(stats.get("speaker_count") or 0) or None
    background_tasks.add_task(
        _process_meeting_job,
        job_id,
        Path(audio_str),
        meeting["filename"],
        selected_model,
        existing_spk_count,
        target_lang,
        None,
        requested_method,
        False,
        meeting.get("reference_summary"),
        selected_output_lang,
        meeting_id,
        True,
    )

    return {
        "job_id": job_id,
        "status": "transcribing",
        "progress": 5,
        "meeting_id": meeting_id,
        "language": target_lang,
    }


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    """Return background job status and progress percentage."""
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    """Request cooperative cancellation for an active background processing job."""
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return {
                "job_id": job_id,
                "status": "unknown",
                "cancelled": False,
                "message": "Job not found or already cleaned up.",
            }
        current_status = job.get("status")
        if current_status in {"done", "failed", "cancelled"}:
            return {
                "job_id": job_id,
                "status": current_status,
                "cancelled": False,
                "message": f"Job has already {current_status}.",
            }
        request_cancel(job_id)
        if current_status == "cancelling":
            return {
                "job_id": job_id,
                "status": "cancelling",
                "cancelled": True,
                "message": "Cancellation already in progress.",
            }
        job["status"] = "cancelling"
        job["stage_label"] = "Stopping processing..."
        job["stage_detail"] = "Waiting for current step to finish cleanly..."
        job["eta_seconds"] = None
        return {
            "job_id": job_id,
            "status": "cancelling",
            "cancelled": True,
            "message": "Cancellation requested. Stopping job...",
        }


@app.get("/api/meetings")
def get_meetings() -> Dict[str, Any]:
    """List saved meetings from SQLite history."""
    return {"meetings": list_meetings()}


@app.get("/api/meetings/{meeting_id}")
def get_meeting_detail(meeting_id: str) -> Dict[str, Any]:
    """Return full details for a specific processed meeting."""
    meeting = get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    return _ensure_comparison_metrics(meeting)


@app.put("/api/meetings/{meeting_id}/reference-summary")
def save_reference_summary(
    meeting_id: str, payload: ReferenceSummaryPayload
) -> Dict[str, Any]:
    """Save optional reference summary and recompute comparison ROUGE metrics."""
    meeting = get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    clean_ref = (payload.reference_summary or "").strip() or None
    stats = meeting.get("stats") or {}
    base_words = int(stats.get("word_count") or 0) or count_transcript_words(
        meeting.get("raw_transcript", "")
    )
    updated_comparison = evaluate_comparison_entries(
        meeting.get("comparison"),
        transcript_word_count=base_words,
        reference_summary=clean_ref,
    )
    update_meeting_comparison(meeting_id, updated_comparison, clean_ref)
    refreshed = get_meeting(meeting_id)
    assert refreshed is not None
    return _ensure_comparison_metrics(refreshed)


@app.put("/api/meetings/{meeting_id}/speakers")
def save_speaker_names(
    meeting_id: str, payload: SpeakerNamesPayload
) -> Dict[str, Any]:
    """Save custom speaker display names for a meeting in SQLite."""
    meeting = get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    clean_names = {
        str(k).strip(): str(v).strip()[:80]
        for k, v in (payload.speaker_names or {}).items()
        if str(k).strip() and str(v).strip()
    }
    update_speaker_names(meeting_id, clean_names)
    refreshed = get_meeting(meeting_id)
    assert refreshed is not None
    return _ensure_comparison_metrics(refreshed)


@app.delete("/api/meetings/{meeting_id}")
def remove_meeting(meeting_id: str) -> Dict[str, Any]:
    """Delete a meeting from SQLite history, remove its RAG chunks and saved audio."""
    existing = get_meeting(meeting_id)
    deleted = delete_meeting(meeting_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    if existing and existing.get("audio_path"):
        try:
            audio_p = Path(existing["audio_path"])
            if audio_p.exists():
                audio_p.unlink()
        except OSError:
            pass
    try:
        delete_meeting_chunks(meeting_id)
    except Exception:
        pass
    return {"deleted": True, "id": meeting_id}


@app.get("/api/rag/status")
def rag_status() -> Dict[str, Any]:
    """Return RAG index counts compared against saved meetings in SQLite."""
    stats = get_index_stats()
    all_meetings = list_meetings()
    all_ids = {str(m["id"]) for m in all_meetings}
    indexed_ids = set(stats["indexed_meeting_ids"])
    unindexed = len(all_ids - indexed_ids)
    return {
        "total_chunks": stats["total_chunks"],
        "indexed_meetings_count": stats["indexed_meetings_count"],
        "total_meetings_count": len(all_meetings),
        "unindexed_count": unindexed,
        "indexed_meeting_ids": stats["indexed_meeting_ids"],
        "embedding_model": stats.get("embedding_model"),
        "indexed_embedding_model": stats.get("indexed_embedding_model"),
        "reindex_needed": stats.get("reindex_needed", False),
        "embedding_note": stats.get("embedding_note"),
    }


@app.post("/api/rag/index")
def index_existing_meetings_endpoint() -> Dict[str, Any]:
    """Index all existing SQLite meetings not yet stored in ChromaDB."""
    summary_rows = list_meetings()
    full_records = [
        detail
        for row in summary_rows
        if (detail := get_meeting(row["id"])) is not None
    ]
    return index_unindexed_meetings(full_records)


@app.post("/api/ask")
def ask_meetings_endpoint(payload: AskQuestionPayload) -> Dict[str, Any]:
    """Answer a question over indexed meeting chunks (all meetings or a single meeting_id)."""
    clean_q = (payload.question or "").strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    target_id = (payload.meeting_id or "").strip() or None
    if target_id and get_meeting(target_id) is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    try:
        return answer_question(clean_q, meeting_id=target_id, top_k=5)
    except FriendlyRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/meetings/{meeting_id}/export")
def export_meeting(
    meeting_id: str,
    format: str = Query("pdf", pattern="^(pdf|docx|txt)$"),
    report_type: str = Query("mom", pattern="^(mom|comparison|transcript)$"),
    include_transcript: bool = Query(False),
    include_technical_details: bool = Query(False),
    tz_offset_minutes: Optional[int] = Query(None),
    tz_label: Optional[str] = Query(None),
) -> FileResponse:
    """Export MOM (short by default), standalone Transcript (PDF/DOCX/TXT), or Comparison report."""
    meeting = get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    meeting = _ensure_comparison_metrics(meeting)
    comp_export_rows = _build_export_comparison_rows(meeting)
    safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", meeting["title"]).strip("_") or meeting_id
    speaker_names: Dict[str, str] = meeting.get("speaker_names") or {}
    stats = meeting.get("stats", {})

    def _map_speaker(raw_label: str) -> str:
        clean = str(raw_label or "").strip()
        return speaker_names.get(clean, clean)

    mapped_segments = [
        {
            **seg,
            "speaker": _map_speaker(seg.get("speaker") or "Speaker 1"),
        }
        for seg in (meeting.get("segments") or [])
        if str(seg.get("text") or "").strip()
    ]
    if not mapped_segments and (meeting.get("raw_transcript") or "").strip():
        mapped_segments = [
            {
                "id": 0,
                "start": 0.0,
                "end": float(stats.get("duration_sec") or 0.0),
                "start_str": "00:00",
                "end_str": f"{int(float(stats.get('duration_sec') or 0) // 60):02d}:{int(float(stats.get('duration_sec') or 0) % 60):02d}",
                "speaker": _map_speaker("Speaker 1"),
                "text": str(meeting.get("raw_transcript") or "").strip(),
            }
        ]

    if report_type == "transcript":
        if not mapped_segments:
            raise HTTPException(
                status_code=400,
                detail="No transcript content is available for this meeting.",
            )
        if format == "txt":
            output_path = EXPORT_DIR / f"Transcript_{safe_slug}_{meeting_id}.txt"
            MeetingReportGenerator.generate_transcript_txt(
                output_path=str(output_path),
                title=meeting["title"],
                segments=mapped_segments,
                language=meeting.get("language"),
                created_at=meeting.get("created_at"),
                duration_sec=stats.get("duration_sec", 0),
                tz_offset_minutes=tz_offset_minutes,
                tz_label=tz_label,
            )
            return FileResponse(
                path=str(output_path),
                media_type="text/plain; charset=utf-8",
                filename=f"{safe_slug}_Transcript.txt",
            )
        if format == "pdf":
            output_path = EXPORT_DIR / f"Transcript_{safe_slug}_{meeting_id}.pdf"
            MeetingReportGenerator.generate_transcript_pdf(
                output_path=str(output_path),
                title=meeting["title"],
                segments=mapped_segments,
                language=meeting.get("language"),
                created_at=meeting.get("created_at"),
                duration_sec=stats.get("duration_sec", 0),
                tz_offset_minutes=tz_offset_minutes,
                tz_label=tz_label,
            )
            return FileResponse(
                path=str(output_path),
                media_type="application/pdf",
                filename=f"{safe_slug}_Transcript.pdf",
            )
        output_path = EXPORT_DIR / f"Transcript_{safe_slug}_{meeting_id}.docx"
        MeetingReportGenerator.generate_transcript_docx(
            output_path=str(output_path),
            title=meeting["title"],
            segments=mapped_segments,
            language=meeting.get("language"),
            created_at=meeting.get("created_at"),
            duration_sec=stats.get("duration_sec", 0),
            tz_offset_minutes=tz_offset_minutes,
            tz_label=tz_label,
        )
        return FileResponse(
            path=str(output_path),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            filename=f"{safe_slug}_Transcript.docx",
        )

    if format == "txt":
        raise HTTPException(
            status_code=400,
            detail="TXT format is only supported for transcript downloads (report_type=transcript).",
        )

    if report_type == "comparison":
        if not comp_export_rows:
            raise HTTPException(
                status_code=400,
                detail="No method comparison data is available for this meeting.",
            )
        if format == "pdf":
            output_path = EXPORT_DIR / f"Comparison_{safe_slug}_{meeting_id}.pdf"
            MeetingReportGenerator.generate_comparison_pdf(
                output_path=str(output_path),
                title=meeting["title"],
                comparison_metrics=comp_export_rows,
                language=meeting.get("language"),
            )
            return FileResponse(
                path=str(output_path),
                media_type="application/pdf",
                filename=f"{safe_slug}_Comparison.pdf",
            )
        output_path = EXPORT_DIR / f"Comparison_{safe_slug}_{meeting_id}.docx"
        MeetingReportGenerator.generate_comparison_docx(
            output_path=str(output_path),
            title=meeting["title"],
            comparison_metrics=comp_export_rows,
            language=meeting.get("language"),
        )
        return FileResponse(
            path=str(output_path),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            filename=f"{safe_slug}_Comparison.docx",
        )

    method_key = meeting.get("used_method") or meeting.get("summarization_method") or "llm"
    req_key = meeting.get("requested_method") or method_key
    method_label = METHOD_LABELS.get(method_key, method_key)
    req_label = METHOD_LABELS.get(req_key, req_key)
    method_routing_note = (
        f"Requested: {req_label}, used: {method_label}"
        if req_key != method_key
        else None
    )

    summary = meeting.get("summary", {})
    overview = summary.get("overview") or ""
    key_points = summary.get("key_points") or []
    decisions_available = summary.get("decisions_available", method_key == "llm")
    actions_available = summary.get("action_items_available", method_key == "llm")

    decisions = list(summary.get("decisions") or []) if decisions_available else []
    raw_actions = list(meeting.get("action_items") or []) if actions_available else []

    mapped_actions = [
        {
            "task": item.get("task", ""),
            "owner": _map_speaker(item.get("owner") or item.get("assignee") or "Unassigned"),
            "assignee": _map_speaker(item.get("owner") or item.get("assignee") or "Unassigned"),
            "deadline": item.get("deadline") or "Not specified",
            "status": item.get("status") or "Open",
        }
        for item in raw_actions
        if str(item.get("task") or "").strip()
    ]

    mapped_participants = [
        {
            "speaker": _map_speaker(p.get("speaker") or "Speaker 1"),
            "seconds": float(p.get("seconds") or 0.0),
            "percentage": float(p.get("percentage") or 0.0),
        }
        for p in (meeting.get("speaker_talk_time") or [])
    ]

    topics_payload = [{"topic": "Discussion Topics", "points": key_points}] if key_points else None
    open_questions = summary.get("open_questions") or summary.get("risks") or None
    technical_details = {
        "whisper_model": meeting.get("whisper_model", "base"),
        "summarization_method": method_label,
        "requested_method": req_label,
        "used_method": method_label,
        "method_routing_note": method_routing_note,
        "processing_time_sec": summary.get("processing_time_sec"),
    }

    quality_warning = (
        LOW_QUALITY_WARNING_MSG
        if meeting.get("quality_level") == "Poor"
        else summary.get("quality_warning")
    )
    if format == "pdf":
        output_path = EXPORT_DIR / f"MOM_{safe_slug}_{meeting_id}.pdf"
        MeetingReportGenerator.generate_pdf(
            output_path=str(output_path),
            title=meeting["title"],
            executive_summary=overview,
            action_items=mapped_actions,
            topics=topics_payload,
            decisions=decisions,
            summarization_method=method_label,
            language=meeting.get("language"),
            created_at=meeting.get("created_at"),
            duration_sec=stats.get("duration_sec", 0),
            participants=mapped_participants,
            open_questions=open_questions,
            segments=mapped_segments,
            technical_details=technical_details,
            include_transcript=include_transcript,
            include_technical_details=include_technical_details,
            quality_warning=quality_warning,
            tz_offset_minutes=tz_offset_minutes,
            tz_label=tz_label,
        )
        return FileResponse(
            path=str(output_path),
            media_type="application/pdf",
            filename=f"{safe_slug}_MOM.pdf",
        )

    output_path = EXPORT_DIR / f"MOM_{safe_slug}_{meeting_id}.docx"
    MeetingReportGenerator.generate_docx(
        output_path=str(output_path),
        title=meeting["title"],
        executive_summary=overview,
        action_items=mapped_actions,
        topics=topics_payload,
        decisions=decisions,
        summarization_method=method_label,
        language=meeting.get("language"),
        created_at=meeting.get("created_at"),
        duration_sec=stats.get("duration_sec", 0),
        participants=mapped_participants,
        open_questions=open_questions,
        segments=mapped_segments,
        technical_details=technical_details,
        include_transcript=include_transcript,
        include_technical_details=include_technical_details,
        quality_warning=quality_warning,
        tz_offset_minutes=tz_offset_minutes,
        tz_label=tz_label,
    )
    return FileResponse(
        path=str(output_path),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"{safe_slug}_MOM.docx",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.api:app", host="0.0.0.0", port=8001, reload=True)
