"""
Unified summarization interface routing across:
- "extractive": TextRank (Graph PageRank)
- "bart": Local dialogue-trained BART (philschmid/bart-large-cnn-samsum) with 900-token chunking
- "llm": Groq Cloud LLM (with HTTP 429 retry) and structured decisions/action items
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from src.cancellation import CancelledError, check_cancelled, interruptible_wait
from src.config import DEFAULT_ABSTRACTIVE_MODEL, MT5_MULTILINGUAL_MODEL
from src.nlp.abstractive import (
    TransformerSummarizer,
    clean_summary_artifacts,
    format_speaker_turns,
)
from src.nlp.action_extractor import ActionItemExtractor
from src.nlp.dialogue_summarizer import DialogueMeetingSummarizer
from src.nlp.llm_summarizer import LLMMeetingSummarizer
from src.nlp.mt5_summarizer import MT5Summarizer
from src.nlp.textrank import TextRankSummarizer

logger = logging.getLogger("brevora.summarizer")

SummarizationMethod = Literal["extractive", "bart", "mt5", "llm"]
VALID_METHODS = {"extractive", "bart", "mt5", "llm"}

METHOD_LABELS: Dict[str, str] = {
    "llm": "LLM (Groq)",
    "bart": "BART (Local Abstractive)",
    "mt5": "mT5 Multilingual - Local",
    "extractive": "Extractive (TextRank)",
}


def resolve_method_for_language(
    requested_method: str,
    language: str = "en",
) -> Tuple[str, Optional[str]]:
    """
    Validate requested summarization method against the transcript language.
    Extractive (multilingual embeddings), mT5, and LLM work for all languages.
    Only BART is English-only and switches to LLM when audio is non-English.
    """
    req = (requested_method or "llm").strip().lower()
    if req not in VALID_METHODS:
        raise ValueError(
            f"Unsupported summarization method '{requested_method}'. Expected one of: extractive, bart, mt5, llm."
        )
    clean_lang = (language or "en").strip().lower()
    is_non_english = clean_lang not in {"", "auto", "en"}
    if is_non_english and req == "bart":
        return (
            "llm",
            f"BART is English-only. LLM (Groq) was used instead for '{clean_lang.upper()}' audio.",
        )
    return req, None

NOT_AVAILABLE_MSG = "Not available for this method"
SHORT_TRANSCRIPT_MSG = "Transcript too short for a meaningful summary"
LOW_QUALITY_WARNING_MSG = (
    "Transcript quality is low. Results may be inaccurate. "
    "Try a larger Whisper model, a clear recording, or set the correct language."
)
NEUTRAL_LOW_QUALITY_TITLE = "Audio transcript (low quality)"
MIN_BART_WORDS = 150

_MEETING_CUE_RE = re.compile(
    r"(?:\?|\b(?:decision|decided|agreed|action|deadline|schedule|agenda|sprint|quarter|roadmap|budget|team|meeting|project|review|follow up)\b|"
    r"(?:बैठक|निर्णय|कार्ययोजना|लक्ष्य|बजट|परियोजना|समीक्षा|शुक्रवार|सोमवार|अगले सप्ताह))",
    re.IGNORECASE,
)


def looks_like_non_meeting(
    text: str,
    quality_level: str = "Good",
    quality_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """
    Detect low-quality transcripts or non-meeting audio (such as songs/lyrics/poetry)
    characterized by poor ASR confidence, high repetition, and absence of meeting cues.
    """
    clean_q = (quality_level or "Good").strip().title()
    if clean_q == "Poor":
        return True, "low_quality"

    qm = quality_metrics or {}
    rep_ratio = float(qm.get("repetition_ratio") or 0.0)
    unclear_share = float(qm.get("unclear_share") or 0.0)

    if rep_ratio <= 0.0 and text:
        toks = [t for t in re.sub(r"\[unclear\]", "", text, flags=re.IGNORECASE).split() if len(t) > 1]
        if len(toks) >= 8:
            bigrams = [tuple(toks[i : i + 2]) for i in range(len(toks) - 1)]
            rep_ratio = 1.0 - (len(set(bigrams)) / max(1, len(bigrams)))

    has_meeting_cues = bool(_MEETING_CUE_RE.search(text or ""))
    if rep_ratio >= 0.24 and not has_meeting_cues:
        return True, "lyrics_or_non_meeting"
    if unclear_share >= 0.18 and not has_meeting_cues:
        return True, "lyrics_or_non_meeting"
    return False, ""

_LANGUAGE_DISPLAY_NAMES = {
    "en": "English",
    "hi": "Hindi (in Devanagari script)",
    "ur": "Urdu (in Arabic/Nastaliq script)",
    "mr": "Marathi (in Devanagari script)",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "zh": "Chinese",
    "pt": "Portuguese",
    "ar": "Arabic",
}


def _build_language_instruction(language: str = "auto", output_language: str = "same") -> str:
    """Construct an explicit language instruction for Groq summarization."""
    out_lang = (output_language or "same").strip().lower()
    src_lang = (language or "auto").strip().lower()
    if out_lang == "en":
        return "Write the title, overview, key_points, decisions, and action_items in clear English."
    if src_lang in _LANGUAGE_DISPLAY_NAMES:
        return (
            f"Write the title, overview, key_points, decisions, and action_items in "
            f"{_LANGUAGE_DISPLAY_NAMES[src_lang]}, matching the language and script of the transcript."
        )
    return (
        "Write the title, overview, key_points, decisions, and action_items in the exact same "
        "language and script as the transcript (e.g., if the transcript is Hindi, respond in Hindi using Devanagari script)."
    )


class FriendlyRateLimitError(RuntimeError):
    """Raised when Groq API rate limit (HTTP 429) persists after retries."""


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Strip optional markdown code fences and parse JSON cleanly."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def summarize_with_groq(
    transcript_text: str,
    groq_api_key: str,
    language: str = "auto",
    output_language: str = "same",
    quality_level: str = "Good",
    quality_metrics: Optional[Dict[str, Any]] = None,
    job_id: Optional[str] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """
    Summarize meeting transcript with Groq API free tier.
    Retries gracefully on HTTP 429 rate-limit errors.
    """
    from groq import Groq

    model_name = (
        os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
        or "llama-3.3-70b-versatile"
    )
    client = Groq(api_key=groq_api_key)
    lang_instruction = _build_language_instruction(language=language, output_language=output_language)
    is_unreliable, reason = looks_like_non_meeting(transcript_text, quality_level, quality_metrics)

    reliability_note = (
        f"\nReliability check: Transcript quality is '{quality_level}' ({reason}). "
        f"Do NOT invent a formal business meeting summary, key points, decisions, or tasks. "
        f'Set "title" to "{NEUTRAL_LOW_QUALITY_TITLE}", briefly state in "overview" that the audio appears unreliable or not a meeting (e.g., music/lyrics/noise), and keep "key_points", "decisions", and "action_items" as empty arrays [].'
        if is_unreliable
        else ""
    )

    prompt = (
        "You are an expert executive meeting assistant. Analyze the meeting transcript "
        "and return ONLY valid JSON (no markdown fences) with these exact keys:\n"
        '- "title": concise meeting title string\n'
        '- "overview": 2-3 sentence executive summary string\n'
        '- "key_points": array of 3-6 concise bullet strings\n'
        '- "decisions": array of agreed decision strings (empty array if none)\n'
        '- "action_items": array of objects with {"task": str, "owner": str, "deadline": str, "priority": "High"|"Medium"|"Low"}\n\n'
        "Honesty rule: If the transcript is unreliable or is not a meeting (for example music or lyrics), "
        "say so briefly instead of inventing discussion points, and leave key_points, decisions, and action_items empty.\n"
        f"{reliability_note}\n"
        f"Language requirement: {lang_instruction}\n\n"
        f"Transcript:\n{transcript_text}"
    )

    max_attempts = 3
    retry_delays = [2, 4, 6]
    last_error: Optional[Exception] = None

    for attempt in range(max_attempts):
        check_cancelled(job_id)
        if cancel_check is not None:
            cancel_check()
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "Output valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            check_cancelled(job_id)
            if cancel_check is not None:
                cancel_check()
            content = completion.choices[0].message.content or "{}"
            data = _parse_json_response(content)
            title_out = data.get("title")
            overview_out = data.get("overview") or data.get("executive_summary") or ""
            key_points_out = list(data.get("key_points") or [])
            decisions_out = list(data.get("decisions") or [])
            actions_raw = list(data.get("action_items") or [])
            if is_unreliable:
                title_out = NEUTRAL_LOW_QUALITY_TITLE
                key_points_out = []
                decisions_out = []
                actions_raw = []
            return {
                "title": title_out,
                "overview": overview_out,
                "key_points": key_points_out,
                "decisions": decisions_out,
                "action_items": [
                    {
                        "task": item.get("task", ""),
                        "owner": item.get("owner") or item.get("assignee") or "Unassigned",
                        "deadline": item.get("deadline") or "Not specified",
                        "priority": item.get("priority") or "Medium",
                    }
                    for item in actions_raw
                    if isinstance(item, dict) and item.get("task")
                ],
            }
        except CancelledError:
            raise
        except Exception as exc:
            last_error = exc
            status_code = getattr(exc, "status_code", None)
            err_msg = str(exc).lower()
            is_rate_limit = (
                status_code == 429
                or "429" in err_msg
                or "rate limit" in err_msg
                or "rate_limit" in err_msg
            )
            if is_rate_limit:
                if attempt < max_attempts - 1:
                    interruptible_wait(retry_delays[attempt], job_id=job_id)
                    if cancel_check is not None:
                        cancel_check()
                    continue
                raise FriendlyRateLimitError(
                    "Groq API rate limit reached (HTTP 429). We retried automatically, "
                    "but the free-tier quota is currently busy. Please wait 30-60 seconds and try again."
                ) from exc
            raise

    raise FriendlyRateLimitError(f"Groq summarization failed after retries: {last_error}")


def _run_llm_summarizer(
    source_text: str,
    start_ts: float,
    language: str = "auto",
    output_language: str = "same",
    quality_level: str = "Good",
    quality_metrics: Optional[Dict[str, Any]] = None,
    job_id: Optional[str] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Execute Groq (if available), else Gemini/OpenAI, else offline fallback."""
    check_cancelled(job_id)
    if cancel_check is not None:
        cancel_check()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    is_unreliable, _ = looks_like_non_meeting(source_text, quality_level, quality_metrics)

    if groq_key:
        groq_res = summarize_with_groq(
            source_text,
            groq_key,
            language=language,
            output_language=output_language,
            quality_level=quality_level,
            quality_metrics=quality_metrics,
            job_id=job_id,
            cancel_check=cancel_check,
        )
        elapsed = round(time.perf_counter() - start_ts, 3)
        return {
            "method": "llm",
            "engine": "groq",
            "title": groq_res.get("title"),
            "overview": groq_res.get("overview", ""),
            "key_points": list(groq_res.get("key_points") or []),
            "decisions": list(groq_res.get("decisions") or []),
            "action_items": list(groq_res.get("action_items") or []),
            "decisions_available": True,
            "action_items_available": True,
            "unavailable_reason": None,
            "quality_warning": LOW_QUALITY_WARNING_MSG if quality_level == "Poor" else None,
            "is_non_meeting": is_unreliable,
            "processing_time_sec": elapsed,
        }

    if gemini_key or openai_key:
        provider = "gemini" if gemini_key else "openai"
        api_key = gemini_key or openai_key
        llm_data = LLMMeetingSummarizer(api_key=api_key, provider=provider).summarize(source_text)
        flat_points: List[str] = []
        for topic in llm_data.get("key_topics") or []:
            if isinstance(topic, dict):
                topic_name = topic.get("topic")
                if topic_name:
                    flat_points.append(topic_name)
                for pt in topic.get("points") or []:
                    flat_points.append(str(pt))
            elif isinstance(topic, str):
                flat_points.append(topic)

        action_items = [
            {
                "task": item.get("task", ""),
                "owner": item.get("assignee") or item.get("owner") or "Unassigned",
                "deadline": item.get("deadline") or "Not specified",
                "priority": item.get("priority") or "Medium",
            }
            for item in (llm_data.get("action_items") or [])
            if isinstance(item, dict) and item.get("task")
        ]
        elapsed = round(time.perf_counter() - start_ts, 3)
        return {
            "method": "llm",
            "engine": provider,
            "title": llm_data.get("title"),
            "overview": llm_data.get("executive_summary", ""),
            "key_points": flat_points[:6],
            "decisions": list(llm_data.get("decisions") or []),
            "action_items": action_items,
            "decisions_available": True,
            "action_items_available": True,
            "unavailable_reason": None,
            "processing_time_sec": elapsed,
        }

    # Offline fallback when no cloud key is configured in .env
    d_res = DialogueMeetingSummarizer().generate_summary(source_text)
    overview = d_res.get("executive_summary", "").strip()
    if len(overview.split()) < 15 and len(source_text.split()) >= 25:
        tr_res = TextRankSummarizer().summarize(source_text, ratio=0.30, max_sentences=5)
        if tr_res.get("summary"):
            overview = tr_res["summary"]

    raw_actions = ActionItemExtractor().extract_actions(source_text)
    action_items = [
        {
            "task": item.get("task", ""),
            "owner": item.get("assignee") or "Unassigned",
            "deadline": item.get("deadline") or "Not specified",
            "priority": item.get("priority") or "Medium",
        }
        for item in raw_actions
    ]
    elapsed = round(time.perf_counter() - start_ts, 3)
    return {
        "method": "llm",
        "engine": "offline_dialogue_fallback",
        "title": None,
        "overview": overview,
        "key_points": list(d_res.get("key_points") or d_res.get("summary_bullets") or []),
        "decisions": list(d_res.get("decisions") or []),
        "action_items": action_items,
        "decisions_available": True,
        "action_items_available": True,
        "unavailable_reason": None,
        "processing_time_sec": elapsed,
    }


def _count_spoken_words(formatted_text: str) -> int:
    """Count spoken words excluding speaker prefixes like 'Speaker 1:'."""
    stripped = re.sub(r"(?m)^[^:\n]{1,40}:\s*", "", formatted_text or "")
    return len(stripped.split())


def summarize(
    transcript: str,
    method: str = "llm",
    language: str = "auto",
    output_language: str = "same",
    quality_level: str = "Good",
    quality_metrics: Optional[Dict[str, Any]] = None,
    job_id: Optional[str] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """
    Unified meeting summarization dispatcher.

    :param transcript: Meeting transcript text (with optional speaker tags).
    :param method: One of "extractive" | "bart" | "mt5" | "llm".
    :param language: Transcript language code (e.g. "hi", "en", "auto").
    :param output_language: "same" to preserve transcript language, or "en" for English.
    :return: Normalized dictionary with overview, key_points, decisions, action_items,
             capability flags, engine name, requested_method, used_method, and processing_time_sec.
    """
    chosen, switch_note = resolve_method_for_language(method or "llm", language or "en")
    requested = (method or "llm").strip().lower()
    logger.info(
        "Summarizing transcript: requested_method=%s used_method=%s language=%s output_language=%s quality=%s",
        requested,
        chosen,
        language,
        output_language,
        quality_level,
    )

    formatted_text = format_speaker_turns(transcript)
    is_unreliable, _ = looks_like_non_meeting(formatted_text, quality_level, quality_metrics)
    low_q_title = NEUTRAL_LOW_QUALITY_TITLE if is_unreliable else None
    low_q_warn = LOW_QUALITY_WARNING_MSG if quality_level == "Poor" else None
    start_ts = time.perf_counter()

    check_cancelled(job_id)
    if cancel_check is not None:
        cancel_check()

    if chosen == "extractive":
        tr_res = TextRankSummarizer().summarize(formatted_text, ratio=0.25, max_sentences=6)
        raw_summary = tr_res.get("summary", "").strip()
        overview = clean_summary_artifacts(raw_summary) if raw_summary else ""
        elapsed = round(time.perf_counter() - start_ts, 3)
        return {
            "method": "extractive",
            "requested_method": requested,
            "used_method": "extractive",
            "engine": "multilingual_textrank",
            "note": tr_res.get("note"),
            "title": low_q_title,
            "overview": overview,
            "key_points": [],  # Do not repeat Executive Summary sentences as Key Points
            "decisions": [],
            "action_items": [],
            "decisions_available": False,
            "action_items_available": False,
            "unavailable_reason": NOT_AVAILABLE_MSG,
            "quality_warning": low_q_warn,
            "is_non_meeting": is_unreliable,
            "processing_time_sec": elapsed,
        }

    if chosen == "mt5":
        mt5_engine = MT5Summarizer(model_name=MT5_MULTILINGUAL_MODEL)
        mt5_res = mt5_engine.summarize(
            formatted_text,
            max_tokens_per_chunk=400,
            cancel_check=cancel_check or (lambda: check_cancelled(job_id)),
        )
        overview = (mt5_res.get("summary") or "").strip()
        elapsed = round(time.perf_counter() - start_ts, 3)
        return {
            "method": "mt5",
            "requested_method": requested,
            "used_method": "mt5",
            "engine": MT5_MULTILINGUAL_MODEL,
            "device": mt5_res.get("device"),
            "note": mt5_res.get("note"),
            "title": low_q_title,
            "overview": overview,
            "key_points": [],
            "decisions": [],
            "action_items": [],
            "decisions_available": False,
            "action_items_available": False,
            "unavailable_reason": NOT_AVAILABLE_MSG,
            "quality_warning": low_q_warn,
            "is_non_meeting": is_unreliable,
            "processing_time_sec": elapsed,
        }

    if chosen == "bart":
        word_count = _count_spoken_words(formatted_text)
        if word_count < MIN_BART_WORDS:
            groq_key = os.environ.get("GROQ_API_KEY", "").strip()
            if groq_key:
                groq_res = summarize_with_groq(
                    formatted_text,
                    groq_key,
                    language=language,
                    output_language=output_language,
                )
                elapsed = round(time.perf_counter() - start_ts, 3)
                groq_overview = groq_res.get("overview", "").strip()
                combined_overview = (
                    f"{SHORT_TRANSCRIPT_MSG} (under {MIN_BART_WORDS} words); used Groq fallback.\n\n{groq_overview}"
                    if groq_overview
                    else SHORT_TRANSCRIPT_MSG
                )
                return {
                    "method": "bart",
                    "requested_method": requested,
                    "used_method": "bart",
                    "engine": "groq_short_fallback",
                    "note": SHORT_TRANSCRIPT_MSG,
                    "title": groq_res.get("title"),
                    "overview": combined_overview,
                    "key_points": list(groq_res.get("key_points") or []),
                    "decisions": list(groq_res.get("decisions") or []),
                    "action_items": list(groq_res.get("action_items") or []),
                    "decisions_available": True,
                    "action_items_available": True,
                    "unavailable_reason": None,
                    "processing_time_sec": elapsed,
                }

            elapsed = round(time.perf_counter() - start_ts, 3)
            return {
                "method": "bart",
                "requested_method": requested,
                "used_method": "bart",
                "engine": "skipped_short_transcript",
                "note": SHORT_TRANSCRIPT_MSG,
                "title": None,
                "overview": SHORT_TRANSCRIPT_MSG,
                "key_points": [],
                "decisions": [],
                "action_items": [],
                "decisions_available": False,
                "action_items_available": False,
                "unavailable_reason": NOT_AVAILABLE_MSG,
                "processing_time_sec": elapsed,
            }

        bart_engine = TransformerSummarizer(model_name=DEFAULT_ABSTRACTIVE_MODEL)
        bart_res = bart_engine.summarize(
            formatted_text,
            max_tokens_per_chunk=900,
            cancel_check=cancel_check or (lambda: check_cancelled(job_id)),
        )
        overview = clean_summary_artifacts(bart_res.get("summary", "").strip())
        elapsed = round(time.perf_counter() - start_ts, 3)
        return {
            "method": "bart",
            "requested_method": requested,
            "used_method": "bart",
            "engine": DEFAULT_ABSTRACTIVE_MODEL,
            "title": None,
            "overview": overview,
            "key_points": [],  # Do not repeat Executive Summary sentences as Key Points
            "decisions": [],
            "action_items": [],
            "decisions_available": False,
            "action_items_available": False,
            "unavailable_reason": NOT_AVAILABLE_MSG,
            "processing_time_sec": elapsed,
        }

    # chosen == "llm"
    res = _run_llm_summarizer(
        formatted_text,
        start_ts,
        language=language,
        output_language=output_language,
        quality_level=quality_level,
        quality_metrics=quality_metrics,
        job_id=job_id,
        cancel_check=cancel_check,
    )
    res["requested_method"] = requested
    res["used_method"] = "llm"
    if switch_note and not res.get("note"):
        res["note"] = switch_note
    return res
