"""
SQLite persistence layer for processed meetings and export/history lookup.
Stores structured summaries, summarization_method, optional method comparisons,
timestamped speaker segments, and talk-time statistics in data/meetings.db.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import DATA_DIR

DB_PATH = DATA_DIR / "meetings.db"


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection and always close it cleanly on exit."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Initialize the meetings table and safely migrate missing columns."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meetings (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                duration REAL NOT NULL DEFAULT 0.0,
                language TEXT NOT NULL DEFAULT 'en',
                language_confidence REAL NOT NULL DEFAULT 1.0,
                detection_mode TEXT NOT NULL DEFAULT 'manual',
                output_language TEXT NOT NULL DEFAULT 'same',
                audio_path TEXT,
                whisper_model TEXT NOT NULL DEFAULT 'base',
                summarization_method TEXT NOT NULL DEFAULT 'llm',
                requested_method TEXT NOT NULL DEFAULT 'llm',
                used_method TEXT NOT NULL DEFAULT 'llm',
                summarizer_engine TEXT NOT NULL DEFAULT 'offline_nlp',
                quality_level TEXT NOT NULL DEFAULT 'Good',
                quality_metrics_json TEXT,
                speaker_count INTEGER NOT NULL DEFAULT 0,
                word_count INTEGER NOT NULL DEFAULT 0,
                segment_count INTEGER NOT NULL DEFAULT 0,
                summary_json TEXT NOT NULL,
                action_items_json TEXT NOT NULL,
                segments_json TEXT NOT NULL,
                speaker_talk_time_json TEXT NOT NULL,
                speaker_names_json TEXT,
                comparison_json TEXT,
                reference_summary TEXT,
                raw_transcript TEXT NOT NULL
            )
            """
        )

        # Safe additive migration for existing databases
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(meetings)").fetchall()
        }
        if "summarization_method" not in existing_cols:
            conn.execute(
                "ALTER TABLE meetings ADD COLUMN summarization_method TEXT NOT NULL DEFAULT 'llm'"
            )
        if "comparison_json" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN comparison_json TEXT")
        if "reference_summary" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN reference_summary TEXT")
        if "language_confidence" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN language_confidence REAL NOT NULL DEFAULT 1.0")
        if "detection_mode" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN detection_mode TEXT NOT NULL DEFAULT 'manual'")
        if "output_language" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN output_language TEXT NOT NULL DEFAULT 'same'")
        if "audio_path" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN audio_path TEXT")
        if "speaker_names_json" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN speaker_names_json TEXT")
        if "requested_method" not in existing_cols:
            conn.execute(
                "ALTER TABLE meetings ADD COLUMN requested_method TEXT NOT NULL DEFAULT 'llm'"
            )
            conn.execute(
                "UPDATE meetings SET requested_method = COALESCE(summarization_method, 'llm')"
            )
        if "used_method" not in existing_cols:
            conn.execute(
                "ALTER TABLE meetings ADD COLUMN used_method TEXT NOT NULL DEFAULT 'llm'"
            )
            conn.execute(
                "UPDATE meetings SET used_method = COALESCE(summarization_method, 'llm')"
            )
        if "quality_level" not in existing_cols:
            conn.execute(
                "ALTER TABLE meetings ADD COLUMN quality_level TEXT NOT NULL DEFAULT 'Good'"
            )
        if "quality_metrics_json" not in existing_cols:
            conn.execute("ALTER TABLE meetings ADD COLUMN quality_metrics_json TEXT")

        conn.commit()


def save_meeting(record: Dict[str, Any]) -> None:
    """Insert or replace a processed meeting record."""
    used_m = record.get("used_method") or record.get("summarization_method", "llm")
    req_m = record.get("requested_method") or used_m
    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO meetings (
                id, title, filename, created_at, duration, language,
                language_confidence, detection_mode, output_language, audio_path,
                whisper_model, summarization_method, requested_method, used_method, summarizer_engine,
                quality_level, quality_metrics_json,
                speaker_count, word_count, segment_count,
                summary_json, action_items_json, segments_json,
                speaker_talk_time_json, speaker_names_json, comparison_json, reference_summary, raw_transcript
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["title"],
                record["filename"],
                record["created_at"],
                float(record.get("duration", 0.0)),
                record.get("language", "en"),
                float(record.get("language_confidence", 1.0)),
                record.get("detection_mode", "manual"),
                record.get("output_language", "same"),
                record.get("audio_path"),
                record.get("whisper_model", "base"),
                used_m,
                req_m,
                used_m,
                record.get("summarizer_engine", "offline_nlp"),
                record.get("quality_level", "Good"),
                json.dumps(record["quality_metrics"]) if record.get("quality_metrics") else None,
                int(record.get("speaker_count", 0)),
                int(record.get("word_count", 0)),
                int(record.get("segment_count", 0)),
                json.dumps(record.get("summary", {})),
                json.dumps(record.get("action_items", [])),
                json.dumps(record.get("segments", [])),
                json.dumps(record.get("speaker_talk_time", [])),
                json.dumps(record["speaker_names"]) if record.get("speaker_names") else None,
                json.dumps(record["comparison"]) if record.get("comparison") else None,
                (record.get("reference_summary") or "").strip() or None,
                record.get("raw_transcript", ""),
            ),
        )
        conn.commit()


def list_meetings() -> List[Dict[str, Any]]:
    """Return lightweight meeting summaries ordered newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, title, filename, created_at, duration, language,
                   language_confidence, detection_mode, output_language,
                   whisper_model, summarization_method, requested_method, used_method,
                   summarizer_engine, quality_level, speaker_count, word_count, segment_count, summary_json
            FROM meetings
            ORDER BY created_at DESC
            """
        ).fetchall()

    results: List[Dict[str, Any]] = []
    for row in rows:
        summary = json.loads(row["summary_json"] or "{}")
        row_keys = set(row.keys())
        results.append(
            {
                "id": row["id"],
                "title": row["title"],
                "filename": row["filename"],
                "created_at": row["created_at"],
                "duration": row["duration"],
                "language": row["language"],
                "language_confidence": float(row["language_confidence"]) if "language_confidence" in row_keys and row["language_confidence"] is not None else 1.0,
                "detection_mode": row["detection_mode"] if "detection_mode" in row_keys and row["detection_mode"] else "manual",
                "output_language": row["output_language"] if "output_language" in row_keys and row["output_language"] else "same",
                "whisper_model": row["whisper_model"],
                "summarization_method": (row["used_method"] if "used_method" in row_keys and row["used_method"] else None) or row["summarization_method"] or "llm",
                "requested_method": (row["requested_method"] if "requested_method" in row_keys and row["requested_method"] else None) or row["summarization_method"] or "llm",
                "used_method": (row["used_method"] if "used_method" in row_keys and row["used_method"] else None) or row["summarization_method"] or "llm",
                "summarizer_engine": row["summarizer_engine"],
                "quality_level": (row["quality_level"] if "quality_level" in row_keys and row["quality_level"] else "Good"),
                "speaker_count": row["speaker_count"],
                "word_count": row["word_count"],
                "segment_count": row["segment_count"],
                "overview": summary.get("overview", ""),
            }
        )
    return results


def get_meeting(meeting_id: str) -> Optional[Dict[str, Any]]:
    """Return full meeting details by ID, or None if not found."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM meetings WHERE id = ?", (meeting_id,)
        ).fetchone()

    if row is None:
        return None

    row_keys = set(row.keys())
    comparison_raw = row["comparison_json"] if "comparison_json" in row_keys else None
    speaker_names_raw = row["speaker_names_json"] if "speaker_names_json" in row_keys else None
    ref_summary = row["reference_summary"] if "reference_summary" in row_keys else None
    audio_path = row["audio_path"] if "audio_path" in row_keys else None
    can_rerun = bool(audio_path and Path(audio_path).exists())
    used_m = (row["used_method"] if "used_method" in row_keys and row["used_method"] else None) or row["summarization_method"] or "llm"
    req_m = (row["requested_method"] if "requested_method" in row_keys and row["requested_method"] else None) or used_m
    quality_raw = row["quality_metrics_json"] if "quality_metrics_json" in row_keys else None
    quality_level = (
        row["quality_level"]
        if "quality_level" in row_keys and row["quality_level"]
        else "Good"
    )
    return {
        "id": row["id"],
        "title": row["title"],
        "filename": row["filename"],
        "created_at": row["created_at"],
        "duration": row["duration"],
        "language": row["language"],
        "language_confidence": float(row["language_confidence"]) if "language_confidence" in row_keys and row["language_confidence"] is not None else 1.0,
        "detection_mode": row["detection_mode"] if "detection_mode" in row_keys and row["detection_mode"] else "manual",
        "output_language": row["output_language"] if "output_language" in row_keys and row["output_language"] else "same",
        "audio_path": audio_path,
        "can_rerun": can_rerun,
        "whisper_model": row["whisper_model"],
        "summarization_method": used_m,
        "requested_method": req_m,
        "used_method": used_m,
        "summarizer_engine": row["summarizer_engine"],
        "quality_level": quality_level,
        "quality_metrics": json.loads(quality_raw) if quality_raw else None,
        "stats": {
            "duration_sec": row["duration"],
            "speaker_count": row["speaker_count"],
            "word_count": row["word_count"],
            "segment_count": row["segment_count"],
        },
        "summary": json.loads(row["summary_json"] or "{}"),
        "action_items": json.loads(row["action_items_json"] or "[]"),
        "segments": json.loads(row["segments_json"] or "[]"),
        "speaker_talk_time": json.loads(row["speaker_talk_time_json"] or "[]"),
        "speaker_names": json.loads(speaker_names_raw) if speaker_names_raw else {},
        "comparison": json.loads(comparison_raw) if comparison_raw else None,
        "reference_summary": ref_summary,
        "raw_transcript": row["raw_transcript"],
    }


def update_meeting_comparison(
    meeting_id: str,
    comparison: Optional[Dict[str, Any]],
    reference_summary: Optional[str],
) -> bool:
    """Persist updated comparison metrics and optional reference summary for a meeting."""
    clean_ref = (reference_summary or "").strip() or None
    comp_json = json.dumps(comparison) if comparison else None
    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE meetings
            SET comparison_json = ?, reference_summary = ?
            WHERE id = ?
            """,
            (comp_json, clean_ref, meeting_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def update_speaker_names(
    meeting_id: str, speaker_names: Dict[str, str]
) -> bool:
    """Persist custom display names for speaker labels in SQLite."""
    clean_map = {
        str(k).strip(): str(v).strip()
        for k, v in (speaker_names or {}).items()
        if str(k).strip() and str(v).strip()
    }
    raw_json = json.dumps(clean_map) if clean_map else None
    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE meetings SET speaker_names_json = ? WHERE id = ?",
            (raw_json, meeting_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def delete_meeting(meeting_id: str) -> bool:
    """Delete a meeting by ID. Returns True if a row was deleted."""
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM meetings WHERE id = ?", (meeting_id,))
        conn.commit()
        return cursor.rowcount > 0


def update_speaker_names(
    meeting_id: str, speaker_names: Dict[str, str]
) -> bool:
    """Persist custom display names for speaker labels in SQLite."""
    clean_map = {
        str(k).strip(): str(v).strip()
        for k, v in (speaker_names or {}).items()
        if str(k).strip() and str(v).strip()
    }
    raw_json = json.dumps(clean_map) if clean_map else None
    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE meetings SET speaker_names_json = ? WHERE id = ?",
            (raw_json, meeting_id),
        )
        conn.commit()
        return cursor.rowcount > 0
