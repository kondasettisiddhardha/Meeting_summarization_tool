"""
Local Multilingual Seq2Seq Summarizer using csebuetnlp/mT5_multilingual_XLSum.
Chunks transcripts at ~400 tokens along speaker-turn boundaries, summarizes each chunk,
and synthesizes combined chunk summaries lazily with thread-safe caching and CUDA support.
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.cancellation import CancelledError
from src.config import MT5_MULTILINGUAL_MODEL
from src.nlp.abstractive import format_speaker_turns

logger = logging.getLogger("brevora.mt5")

MIN_MT5_WORDS = 20
_SHORT_MT5_MSG = "Transcript too short for a meaningful summary"


def clean_multilingual_summary(text: str) -> str:
    """Clean whitespace/punctuation artifacts without appending English periods to Indic/Urdu text."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    cleaned = re.sub(r"<extra_id_\d+>", "", cleaned).strip()
    cleaned = re.sub(r"\s+([.,!?;:।\u0964\u06D4])", r"\1", cleaned).strip()
    if cleaned and cleaned[-1] not in ".!?।\u0964\u06D4":
        if any("\u0900" <= ch <= "\u097f" for ch in cleaned):
            cleaned += "।"
        else:
            cleaned += "."
    return cleaned


class MT5Summarizer:
    """Lazy-loaded, cached multilingual summarizer backed by csebuetnlp/mT5_multilingual_XLSum."""

    _models: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
    _load_lock = threading.Lock()

    def __init__(
        self,
        model_name: str = MT5_MULTILINGUAL_MODEL,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

    def _get_model_and_tokenizer(self) -> Tuple[Any, Any]:
        cache_key = (self.model_name, self.device)
        if cache_key not in MT5Summarizer._models:
            with MT5Summarizer._load_lock:
                if cache_key not in MT5Summarizer._models:
                    logger.info("Loading '%s' lazily on device=%s...", self.model_name, self.device)
                    try:
                        tokenizer = AutoTokenizer.from_pretrained(
                            self.model_name, local_files_only=True
                        )
                        model = AutoModelForSeq2SeqLM.from_pretrained(
                            self.model_name, local_files_only=True
                        )
                    except Exception:
                        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                    model.to(self.device)
                    model.eval()
                    MT5Summarizer._models[cache_key] = (tokenizer, model)
        return MT5Summarizer._models[cache_key]

    @staticmethod
    def _strip_speaker_tags_for_xlsum(text: str) -> str:
        """Keep turn boundaries while removing 'Speaker 1:' tags so XLSum doesn't echo them."""
        cleaned_lines: List[str] = []
        for raw_line in (text or "").splitlines():
            line = re.sub(r"^\[[^\]]+\]\s*", "", raw_line).strip()
            line = re.sub(
                r"^(?:Speaker\s*\d+|[A-Za-z][A-Za-z0-9_\s]{0,30}|M\d+|F\d+)\s*:\s*",
                "",
                line,
                flags=re.IGNORECASE,
            ).strip()
            if line and line.lower() not in {"[unclear]", "[inaudible]"}:
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines)

    @staticmethod
    def _token_len(tokenizer: Any, text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    def _chunk_text_by_tokens(
        self,
        text: str,
        tokenizer: Any,
        max_tokens_per_chunk: int = 400,
    ) -> List[str]:
        """Chunk transcript at ~400 tokens along speaker-turn (newline) boundaries."""
        turns = [line.strip() for line in text.split("\n") if line.strip()]
        if not turns:
            return []

        chunks: List[str] = []
        current_turns: List[str] = []
        current_tokens = 0

        for turn in turns:
            turn_tokens = self._token_len(tokenizer, turn)
            if turn_tokens > max_tokens_per_chunk:
                if current_turns:
                    chunks.append(" ".join(current_turns))
                    current_turns = []
                    current_tokens = 0
                word_buf: List[str] = []
                for word in turn.split():
                    candidate = " ".join(word_buf + [word])
                    if word_buf and self._token_len(tokenizer, candidate) > max_tokens_per_chunk:
                        chunks.append(" ".join(word_buf))
                        word_buf = [word]
                    else:
                        word_buf.append(word)
                if word_buf:
                    chunks.append(" ".join(word_buf))
                continue

            if current_turns and (current_tokens + turn_tokens + 1) > max_tokens_per_chunk:
                chunks.append(" ".join(current_turns))
                current_turns = [turn]
                current_tokens = turn_tokens
            else:
                current_turns.append(turn)
                current_tokens += turn_tokens + (1 if len(current_turns) > 1 else 0)

        if current_turns:
            chunks.append(" ".join(current_turns))
        return chunks

    def _generate_summary(
        self,
        text: str,
        tokenizer: Any,
        model: Any,
        min_new_tokens: int = 16,
        max_new_tokens: int = 96,
    ) -> str:
        normalized = re.sub(r"\s+", " ", text).strip()
        inputs = tokenizer(
            [normalized],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                no_repeat_ngram_size=3,
                num_beams=4,
            )
        return tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    def summarize(
        self,
        text: str,
        max_tokens_per_chunk: int = 400,
        status_callback: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """Summarize multilingual dialogue chunks with cached mT5_multilingual_XLSum."""
        if cancel_check is not None:
            cancel_check()

        formatted = format_speaker_turns(text)
        prose_turns = self._strip_speaker_tags_for_xlsum(formatted)
        if not prose_turns or len(prose_turns.split()) < MIN_MT5_WORDS:
            return {
                "summary": _SHORT_MT5_MSG,
                "note": _SHORT_MT5_MSG,
                "chunk_summaries": [],
                "chunks_processed": 0,
                "model_name": self.model_name,
                "device": self.device,
            }

        tokenizer, model = self._get_model_and_tokenizer()
        if cancel_check is not None:
            cancel_check()
        chunks = self._chunk_text_by_tokens(
            prose_turns, tokenizer, max_tokens_per_chunk=max_tokens_per_chunk
        )
        if not chunks:
            return {
                "summary": _SHORT_MT5_MSG,
                "note": _SHORT_MT5_MSG,
                "chunk_summaries": [],
                "chunks_processed": 0,
                "model_name": self.model_name,
                "device": self.device,
            }

        chunk_summaries: List[str] = []
        total_chunks = len(chunks)
        for idx, chunk in enumerate(chunks):
            if cancel_check is not None:
                cancel_check()
            if status_callback:
                status_callback(f"Summarizing chunk {idx + 1}/{total_chunks} with mT5...")
            try:
                raw_sum = self._generate_summary(chunk, tokenizer, model)
                clean_sum = clean_multilingual_summary(raw_sum)
                if clean_sum:
                    chunk_summaries.append(clean_sum)
            except CancelledError:
                raise
            except Exception as exc:
                logger.warning("mT5 chunk %d failed: %s", idx, exc)
            if cancel_check is not None:
                cancel_check()

        combined = " ".join(chunk_summaries).strip()
        if len(chunks) > 1 and combined:
            if cancel_check is not None:
                cancel_check()
            if status_callback:
                status_callback("Synthesizing combined mT5 chunk summaries...")
            try:
                synthesized = clean_multilingual_summary(
                    self._generate_summary(combined, tokenizer, model)
                )
                # Keep combined if synthesis collapsed into a 1-clause fragment
                final_summary = synthesized if len(synthesized.split()) >= 10 else combined
            except CancelledError:
                raise
            except Exception:
                final_summary = combined
        else:
            final_summary = combined

        return {
            "summary": final_summary,
            "note": None,
            "chunk_summaries": chunk_summaries,
            "chunks_processed": len(chunks),
            "model_name": self.model_name,
            "device": self.device,
        }
