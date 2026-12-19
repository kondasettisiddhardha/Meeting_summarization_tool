"""
ChromaDB + Sentence-Transformers + Groq RAG pipeline for "Ask your meetings".
Splits meeting transcripts into overlapping 3-6 speaker-turn chunks (~200-300 words),
persists embeddings locally in data/chroma, retrieves & re-ranks top-5 excerpts,
and answers strictly from those excerpts via Groq with 429 retry handling.
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.config import CHROMA_DIR, RAG_EMBEDDING_MODEL
from src.nlp.embeddings import get_multilingual_embedder
from src.nlp.summarizer import FriendlyRateLimitError


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / Groq rate-limit exceptions."""
    return (
        getattr(exc, "status_code", None) == 429
        or "429" in str(exc)
        or "rate_limit" in str(exc).lower()
        or "rate limit" in str(exc).lower()
    )

COLLECTION_NAME = "meeting_chunks"
NOT_FOUND_ANSWER = "I couldn't find this in the meetings."

_CHROMA_LOCK = threading.Lock()
_CHROMA_CLIENTS: Dict[str, Any] = {}
_MODEL_MARKER_FILENAME = ".embedding_model"

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "is", "it", "of",
    "on", "or", "that", "the", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "whom", "why", "will", "with", "about", "our",
}


def _get_embedder(model_name: str = RAG_EMBEDDING_MODEL) -> Any:
    """Return the shared cached multilingual SentenceTransformer model."""
    return get_multilingual_embedder(model_name)


def _marker_path(persist_dir: Optional[Path] = None) -> Path:
    target_dir = Path(persist_dir or CHROMA_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / _MODEL_MARKER_FILENAME


def _read_indexed_model(persist_dir: Optional[Path] = None) -> Optional[str]:
    marker = _marker_path(persist_dir)
    if marker.exists():
        val = marker.read_text(encoding="utf-8").strip()
        return val or None
    return None


def _write_indexed_model(model_name: str = RAG_EMBEDDING_MODEL, persist_dir: Optional[Path] = None) -> None:
    _marker_path(persist_dir).write_text(model_name, encoding="utf-8")


def _reset_collection(persist_dir: Optional[Path] = None) -> Any:
    """Drop and recreate the ChromaDB collection cleanly (used when embedding model upgrades)."""
    target_dir = Path(persist_dir or CHROMA_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    key = str(target_dir)

    with _CHROMA_LOCK:
        client = _CHROMA_CLIENTS.get(key)
        if client is None:
            import chromadb

            client = chromadb.PersistentClient(path=key)
            _CHROMA_CLIENTS[key] = client
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )


def _get_collection(persist_dir: Optional[Path] = None) -> Any:
    """Return a persistent ChromaDB collection under data/chroma (or custom path)."""
    target_dir = Path(persist_dir or CHROMA_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    key = str(target_dir)

    with _CHROMA_LOCK:
        client = _CHROMA_CLIENTS.get(key)
        if client is None:
            import chromadb

            client = chromadb.PersistentClient(path=key)
            _CHROMA_CLIENTS[key] = client
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )


def _format_sec_timestamp(sec: float) -> str:
    total = max(0, int(round(sec)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _extract_turns(meeting: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Build normalized speaker turns from structured segments or raw_transcript text.
    """
    segments = meeting.get("segments") or []
    turns: List[Dict[str, Any]] = []

    if segments:
        for seg in segments:
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            start_val = float(seg.get("start") or 0.0)
            end_val = float(seg.get("end") or start_val)
            turns.append(
                {
                    "speaker": str(seg.get("speaker") or "Speaker 1").strip(),
                    "text": text,
                    "start": start_val,
                    "end": end_val,
                    "start_time": str(seg.get("start_str") or _format_sec_timestamp(start_val)),
                    "end_time": str(seg.get("end_str") or _format_sec_timestamp(end_val)),
                }
            )
        if turns:
            return turns

    raw = str(meeting.get("raw_transcript") or "").strip()
    if not raw:
        return []

    turn_pattern = re.compile(
        r"^(?:\[([^\]]+?)\s*->\s*([^\]]+?)\]\s*)?([^:\n]{1,48}):\s*(.+)$"
    )
    cursor_sec = 0.0
    for line in raw.splitlines():
        clean = line.strip()
        if not clean:
            continue
        match = turn_pattern.match(clean)
        if match:
            ts_a, ts_b, spk, body = match.groups()
            spk = spk.strip()
            body = body.strip()
            # Skip non-dialogue metadata header lines (e.g. "Meeting Title: ...") only if clearly header-like
            if spk.lower() in {"attendees", "meeting title", "date", "evaluation panel"}:
                start_t = ts_a.strip() if ts_a else _format_sec_timestamp(cursor_sec)
                end_t = ts_b.strip() if ts_b else _format_sec_timestamp(cursor_sec + 5.0)
                turns.append(
                    {
                        "speaker": "Agenda / Context",
                        "text": f"{spk}: {body}",
                        "start": cursor_sec,
                        "end": cursor_sec + 5.0,
                        "start_time": start_t,
                        "end_time": end_t,
                    }
                )
            else:
                start_t = ts_a.strip() if ts_a else _format_sec_timestamp(cursor_sec)
                end_t = ts_b.strip() if ts_b else _format_sec_timestamp(cursor_sec + 5.0)
                turns.append(
                    {
                        "speaker": spk,
                        "text": body,
                        "start": cursor_sec,
                        "end": cursor_sec + 5.0,
                        "start_time": start_t,
                        "end_time": end_t,
                    }
                )
            cursor_sec += 5.0
        else:
            turns.append(
                {
                    "speaker": "Transcript",
                    "text": clean,
                    "start": cursor_sec,
                    "end": cursor_sec + 5.0,
                    "start_time": _format_sec_timestamp(cursor_sec),
                    "end_time": _format_sec_timestamp(cursor_sec + 5.0),
                }
            )
            cursor_sec += 5.0

    return turns


def chunk_meeting_transcript(
    meeting: Dict[str, Any],
    min_turns: int = 3,
    max_turns: int = 6,
    target_min_words: int = 180,
    target_max_words: int = 300,
    overlap_turns: int = 1,
) -> List[Dict[str, Any]]:
    """
    Split a meeting transcript into overlapping chunks of 3-6 consecutive speaker turns
    (~200-300 words target) with metadata: meeting_id, title, date, speakers, start_time, end_time.
    """
    turns = _extract_turns(meeting)
    if not turns:
        return []

    meeting_id = str(meeting["id"])
    title = str(meeting.get("title") or "Untitled Meeting")
    date_str = str(meeting.get("created_at") or "")[:10] or "Unknown"

    chunks: List[Dict[str, Any]] = []
    n = len(turns)
    start_idx = 0

    while start_idx < n:
        end_idx = start_idx
        word_total = 0

        while end_idx < n and (end_idx - start_idx) < max_turns:
            turn_words = len(turns[end_idx]["text"].split())
            if (end_idx - start_idx) >= min_turns and (word_total + turn_words) > target_max_words:
                break
            word_total += turn_words
            end_idx += 1
            if (end_idx - start_idx) >= min_turns and word_total >= target_min_words:
                break

        if end_idx == start_idx:
            end_idx = min(n, start_idx + 1)

        slice_turns = turns[start_idx:end_idx]
        unique_speakers = list(dict.fromkeys(t["speaker"] for t in slice_turns if t["speaker"]))
        chunk_lines = [f"{t['speaker']}: {t['text']}" for t in slice_turns]
        chunk_text = "\n".join(chunk_lines)

        chunks.append(
            {
                "id": f"{meeting_id}_chunk_{len(chunks)}",
                "text": chunk_text,
                "metadata": {
                    "meeting_id": meeting_id,
                    "title": title,
                    "date": date_str,
                    "speakers": ", ".join(unique_speakers) if unique_speakers else "Speaker 1",
                    "start_time": slice_turns[0]["start_time"],
                    "end_time": slice_turns[-1]["end_time"],
                    "start_sec": float(slice_turns[0]["start"]),
                },
            }
        )

        if end_idx >= n:
            break

        step = max(1, (end_idx - start_idx) - overlap_turns)
        start_idx += step

    return chunks


def index_meeting(
    meeting: Dict[str, Any],
    force: bool = False,
    persist_dir: Optional[Path] = None,
) -> int:
    """Embed and store a meeting's chunks in ChromaDB. Returns number of chunks indexed."""
    meeting_id = str(meeting["id"])
    collection = _get_collection(persist_dir)

    existing = collection.get(where={"meeting_id": meeting_id}, include=[])
    existing_ids = existing.get("ids") or []
    if existing_ids and not force:
        return 0
    if existing_ids and force:
        collection.delete(where={"meeting_id": meeting_id})

    chunks = chunk_meeting_transcript(meeting)
    if not chunks:
        return 0

    embedder = _get_embedder()
    texts = [c["text"] for c in chunks]
    vectors = embedder.encode(texts, normalize_embeddings=True).tolist()

    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
        embeddings=vectors,
    )
    if _read_indexed_model(persist_dir) is None:
        _write_indexed_model(RAG_EMBEDDING_MODEL, persist_dir)
    return len(chunks)


def delete_meeting_chunks(meeting_id: str, persist_dir: Optional[Path] = None) -> None:
    """Remove all indexed chunks belonging to a deleted meeting."""
    collection = _get_collection(persist_dir)
    existing = collection.get(where={"meeting_id": str(meeting_id)}, include=[])
    if existing.get("ids"):
        collection.delete(where={"meeting_id": str(meeting_id)})


def get_index_stats(persist_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Return current ChromaDB chunk count, indexed meeting IDs, and model migration state."""
    collection = _get_collection(persist_dir)
    all_rows = collection.get(include=["metadatas"])
    ids = all_rows.get("ids") or []
    metadatas = all_rows.get("metadatas") or []
    indexed_ids = sorted(
        {str(m["meeting_id"]) for m in metadatas if isinstance(m, dict) and m.get("meeting_id")}
    )
    indexed_model = _read_indexed_model(persist_dir)
    reindex_needed = bool(len(ids) > 0 and indexed_model != RAG_EMBEDDING_MODEL)
    embedding_note = (
        f"Multilingual embedding model ({RAG_EMBEDDING_MODEL}) is active. "
        + (
            "Existing meetings were indexed with an older model and should be re-indexed."
            if reindex_needed
            else "All indexed meetings use the multilingual embedder."
        )
    )
    return {
        "total_chunks": len(ids),
        "indexed_meetings_count": len(indexed_ids),
        "indexed_meeting_ids": indexed_ids,
        "embedding_model": RAG_EMBEDDING_MODEL,
        "indexed_embedding_model": indexed_model or ("all-MiniLM-L6-v2" if ids else RAG_EMBEDDING_MODEL),
        "reindex_needed": reindex_needed,
        "embedding_note": embedding_note,
    }


def index_unindexed_meetings(
    meetings: Iterable[Dict[str, Any]],
    persist_dir: Optional[Path] = None,
    force_reindex_on_model_change: bool = True,
) -> Dict[str, Any]:
    """
    Index all meetings from SQLite not yet in ChromaDB.
    If the stored embedding model differs from RAG_EMBEDDING_MODEL, reset the vector
    store and re-index all meetings so multilingual vectors remain consistent.
    """
    stats_before = get_index_stats(persist_dir)
    model_upgraded = bool(force_reindex_on_model_change and stats_before["reindex_needed"])
    if model_upgraded:
        _reset_collection(persist_dir)
        already_indexed = set()
    else:
        already_indexed = set(stats_before["indexed_meeting_ids"])

    indexed_count = 0
    skipped_count = 0
    chunks_added = 0

    for meeting in meetings:
        mid = str(meeting["id"])
        if mid in already_indexed and not model_upgraded:
            skipped_count += 1
            continue
        added = index_meeting(meeting, force=model_upgraded, persist_dir=persist_dir)
        if added > 0:
            indexed_count += 1
            chunks_added += added
        else:
            skipped_count += 1

    _write_indexed_model(RAG_EMBEDDING_MODEL, persist_dir)
    stats_after = get_index_stats(persist_dir)
    return {
        "indexed_meetings": indexed_count,
        "skipped_meetings": skipped_count,
        "total_chunks_added": chunks_added,
        "total_chunks": stats_after["total_chunks"],
        "indexed_meetings_count": stats_after["indexed_meetings_count"],
        "reindexed_for_multilingual": model_upgraded,
        "embedding_model": RAG_EMBEDDING_MODEL,
        "reindex_needed": stats_after["reindex_needed"],
        "embedding_note": stats_after["embedding_note"],
    }


def _tokenize_keywords(text: str) -> List[str]:
    # Support Latin, Devanagari, Urdu/Arabic, and Indic tokens cleanly
    tokens = re.findall(r"[^\W_]{2,}|[\u0900-\u097F\u0600-\u06FF\u0980-\u0DFF]{2,}", (text or "").lower(), re.UNICODE)
    return [t for t in tokens if t not in _STOPWORDS]


def _keyword_rerank_score(query_tokens: List[str], doc_text: str) -> float:
    if not query_tokens or not doc_text:
        return 0.0
    doc_lower = doc_text.lower()
    doc_tokens = set(re.findall(r"[^\W_]{2,}|[\u0900-\u097F\u0600-\u06FF\u0980-\u0DFF]{2,}", doc_lower, re.UNICODE))
    matched = sum(1 for t in query_tokens if t in doc_tokens)
    coverage = matched / max(1, len(set(query_tokens)))
    # Small boost when consecutive query keywords appear near each other
    bigram_bonus = 0.0
    for i in range(len(query_tokens) - 1):
        if f"{query_tokens[i]} {query_tokens[i + 1]}" in doc_lower:
            bigram_bonus = 0.15
            break
    return min(1.0, coverage + bigram_bonus)


def retrieve_chunks(
    question: str,
    meeting_id: Optional[str] = None,
    top_k: int = 5,
    persist_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve top_k chunks from ChromaDB filtered by optional meeting_id,
    re-ranking dense cosine similarity with keyword/phrase overlap.
    """
    clean_q = (question or "").strip()
    if not clean_q:
        return []

    collection = _get_collection(persist_dir)
    where_filter = {"meeting_id": str(meeting_id)} if meeting_id else None

    if where_filter:
        in_scope = len((collection.get(where=where_filter, include=[])).get("ids") or [])
    else:
        in_scope = collection.count()

    if in_scope == 0:
        return []

    fetch_k = min(in_scope, max(top_k * 3, 15))
    embedder = _get_embedder()
    q_vec = embedder.encode([clean_q], normalize_embeddings=True).tolist()

    query_kwargs: Dict[str, Any] = {
        "query_embeddings": q_vec,
        "n_results": fetch_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    raw = collection.query(**query_kwargs)
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    q_tokens = _tokenize_keywords(clean_q)
    candidates: List[Tuple[float, Dict[str, Any]]] = []

    for doc, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        vec_sim = max(0.0, 1.0 - float(dist or 0.0))
        kw_score = _keyword_rerank_score(q_tokens, doc or "")
        combined = 0.75 * vec_sim + 0.25 * kw_score

        candidates.append(
            (
                combined,
                {
                    "meeting_id": str(meta.get("meeting_id") or ""),
                    "title": str(meta.get("title") or "Untitled Meeting"),
                    "date": str(meta.get("date") or ""),
                    "speaker": str(meta.get("speakers") or "Speaker 1"),
                    "start_time": str(meta.get("start_time") or "00:00"),
                    "end_time": str(meta.get("end_time") or "00:00"),
                    "start_sec": float(meta.get("start_sec") or 0.0),
                    "text": str(doc or ""),
                    "score": round(combined, 4),
                },
            )
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in candidates[:top_k]]


def _ask_groq_with_excerpts(question: str, sources: List[Dict[str, Any]]) -> str:
    """Send retrieved excerpts + question to Groq with strict grounding and 429 retry."""
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured in .env. Add GROQ_API_KEY to use 'Ask your meetings'."
        )

    from groq import Groq

    excerpts_block = "\n\n".join(
        f"[Excerpt {i + 1} | Meeting: {src['title']} | Date: {src['date']} | "
        f"Speaker(s): {src['speaker']} | Time: {src['start_time']} -> {src['end_time']}]\n{src['text']}"
        for i, src in enumerate(sources)
    )

    system_prompt = (
        "You are a factual multilingual meeting assistant. Answer the user's question ONLY from the "
        "provided meeting excerpts. Do not invent facts, extrapolate, or use outside knowledge. "
        "Answer in the language of the user's question (or the excerpts' language if appropriate). "
        f"If the answer is not explicitly supported by the provided excerpts, reply exactly with: "
        f"\"{NOT_FOUND_ANSWER}\""
    )
    user_prompt = f"MEETING EXCERPTS:\n{excerpts_block}\n\nQUESTION:\n{question}"

    model_name = (
        os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
        or "llama-3.3-70b-versatile"
    )
    client = Groq(api_key=api_key)
    max_attempts = 4
    retry_delays = [2.0, 4.0, 8.0]
    last_exc: Optional[Exception] = None

    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=600,
            )
            return (response.choices[0].message.content or "").strip() or NOT_FOUND_ANSWER
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit_error(exc):
                if attempt < len(retry_delays):
                    time.sleep(retry_delays[attempt])
                    continue
                raise FriendlyRateLimitError(
                    "Groq API rate limit (HTTP 429) reached while answering your question. "
                    "Please wait a few seconds and try again."
                ) from exc
            raise

    raise FriendlyRateLimitError(f"Groq request failed: {last_exc}")


def answer_question(
    question: str,
    meeting_id: Optional[str] = None,
    top_k: int = 5,
    persist_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Retrieve top_k relevant chunks for a question and synthesize a strictly grounded Groq answer.
    """
    clean_q = (question or "").strip()
    if not clean_q:
        raise ValueError("Question cannot be empty.")

    sources = retrieve_chunks(
        clean_q,
        meeting_id=meeting_id,
        top_k=top_k,
        persist_dir=persist_dir,
    )
    if not sources:
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    answer = _ask_groq_with_excerpts(clean_q, sources)
    if NOT_FOUND_ANSWER.lower() in answer.lower() and len(answer) <= len(NOT_FOUND_ANSWER) + 12:
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    public_sources = [
        {
            "meeting_id": src["meeting_id"],
            "title": src["title"],
            "speaker": src["speaker"],
            "start_time": src["start_time"],
            "end_time": src["end_time"],
            "start_sec": src["start_sec"],
            "text": src["text"],
        }
        for src in sources
    ]
    return {"answer": answer, "sources": public_sources}
