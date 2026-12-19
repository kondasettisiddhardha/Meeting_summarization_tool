"""
Abstractive Summarizer using Hugging Face Transformers (philschmid/bart-large-cnn-samsum).
Formats speaker turns cleanly, chunks at ~900 tokens along speaker-turn boundaries,
summarizes each chunk, synthesizes the combined summary, and removes dialogue artifacts.
"""
from __future__ import annotations

import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.cancellation import CancelledError

_RAW_SPEAKER_RE = re.compile(
    r"^(?:[MF]\d+|SPEAKER[_\s-]?\d+|Speaker[_\s-]?\d+|Participant|Speaker|Unknown)$",
    re.IGNORECASE,
)


def format_speaker_turns(text: str) -> str:
    """
    Normalize transcript turns to clean 'Speaker 1: text' formatting before summarizing.
    Strips timestamp prefixes and replaces raw diarization tags like 'M1'/'F1'/'SPEAKER_00'
    with consistent sequential labels ('Speaker 1', 'Speaker 2', ...).
    """
    lines = [line.strip() for line in (text or "").split("\n") if line.strip()]
    if not lines:
        return ""

    label_map: Dict[str, str] = {}
    speaker_idx = 1
    formatted_lines: List[str] = []

    for line in lines:
        # Remove leading timestamp markers such as [00:00 -> 00:02]
        clean_line = re.sub(r"^\[[^\]]+\]\s*", "", line).strip()
        if not clean_line:
            continue

        if ":" in clean_line:
            prefix, content = clean_line.split(":", 1)
            raw_label = prefix.strip()
            content = content.strip()
            if not content:
                continue

            if _RAW_SPEAKER_RE.match(raw_label):
                norm_key = raw_label.upper()
                if norm_key not in label_map:
                    label_map[norm_key] = f"Speaker {speaker_idx}"
                    speaker_idx += 1
                formatted_lines.append(f"{label_map[norm_key]}: {content}")
            else:
                formatted_lines.append(f"{raw_label}: {content}")
        else:
            formatted_lines.append(clean_line)

    return "\n".join(formatted_lines)


def clean_summary_artifacts(text: str) -> str:
    """
    Post-process generated summary text to remove conversational attribution artifacts
    such as 'says Speaker 1' without introducing gendered pronouns.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    # Remove leading attribution phrases like "Speaker 1 says that ..."
    cleaned = re.sub(
        r"(?:(?<=^)|(?<=[.!?]\s))Speaker\s+\d+\s+(?:says|said|notes|noted|mentions|mentioned|adds|added)\s+(?:that\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Remove trailing or mid-sentence ", says Speaker 1" / "says Speaker 1"
    cleaned = re.sub(
        r",?\s*\b(?:says|said|according to|as noted by|as said by)\s+Speaker\s+\d+\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\bSpeaker\s+\d+\s+(?:says|said)\b(?:\s+that\b)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Normalize spacing around punctuation
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"([.,!?;:])(?=[A-Za-z])", r"\1 ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"^[,\s;:-]+", "", cleaned).strip()

    if cleaned:
        if cleaned[0].isascii():
            cleaned = cleaned[0].upper() + cleaned[1:]
        if cleaned[-1] not in ".!?।\u0964\u06D4":
            cleaned += "।" if any("\u0900" <= ch <= "\u097f" for ch in cleaned) else "."

    return cleaned


class TransformerSummarizer:
    """Local dialogue-trained neural transformer summarizer (philschmid/bart-large-cnn-samsum)."""

    _models: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
    _load_lock = threading.Lock()

    def __init__(
        self,
        model_name: str = "philschmid/bart-large-cnn-samsum",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

    def _get_model_and_tokenizer(self) -> Tuple[Any, Any]:
        """Load the tokenizer and Seq2Seq model once per (model_name, device) and reuse."""
        cache_key = (self.model_name, self.device)
        if cache_key not in TransformerSummarizer._models:
            with TransformerSummarizer._load_lock:
                if cache_key not in TransformerSummarizer._models:
                    print(
                        f"[Abstractive] Loading '{self.model_name}' once on device={self.device}..."
                    )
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
                    TransformerSummarizer._models[cache_key] = (tokenizer, model)
        return TransformerSummarizer._models[cache_key]

    def _token_len(self, tokenizer: Any, text: str) -> int:
        """Count tokens without special tokens."""
        return len(tokenizer.encode(text, add_special_tokens=False))

    def _chunk_text_by_tokens(
        self, text: str, tokenizer: Any, max_tokens_per_chunk: int = 900
    ) -> List[str]:
        """
        Chunk transcript at ~900 tokens along speaker-turn (newline) boundaries.
        If a single turn exceeds max_tokens_per_chunk, split it safely by words.
        """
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
                    chunks.append("\n".join(current_turns))
                    current_turns = []
                    current_tokens = 0

                words = turn.split()
                word_buf: List[str] = []
                for word in words:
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
                chunks.append("\n".join(current_turns))
                current_turns = [turn]
                current_tokens = turn_tokens
            else:
                current_turns.append(turn)
                current_tokens += turn_tokens + (1 if len(current_turns) > 1 else 0)

        if current_turns:
            chunks.append("\n".join(current_turns))

        return chunks

    def _generate_summary(
        self,
        text: str,
        tokenizer: Any,
        model: Any,
        min_new_tokens: int = 30,
        max_new_tokens: int = 160,
    ) -> str:
        """Run Seq2Seq generation on a single chunk within positional token limits."""
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])

        safe_max = max(28, min(max_new_tokens, max(36, int(input_len * 0.7))))
        safe_min = max(12, min(min_new_tokens, max(12, safe_max // 2)))

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=safe_max,
                min_new_tokens=safe_min,
                num_beams=4,
                length_penalty=2.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def summarize(
        self,
        text: str,
        min_length: int = 30,
        max_length: int = 160,
        max_tokens_per_chunk: int = 900,
        status_callback: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """
        Generate abstractive summary using cached dialogue-trained BART model.
        Formats turns as 'Speaker 1: text', chunks at ~900 tokens along speaker turns,
        summarizes each chunk, synthesizes combined result, and removes artifacts.
        """
        if cancel_check is not None:
            cancel_check()

        formatted = format_speaker_turns(text)
        if not formatted or len(formatted.split()) < 15:
            return {
                "summary": clean_summary_artifacts(formatted),
                "chunk_summaries": [],
                "chunks_processed": 0,
                "model_name": self.model_name,
            }

        tokenizer, model = self._get_model_and_tokenizer()
        if cancel_check is not None:
            cancel_check()
        chunks = self._chunk_text_by_tokens(
            formatted, tokenizer, max_tokens_per_chunk=max_tokens_per_chunk
        )
        if not chunks:
            return {
                "summary": "",
                "chunk_summaries": [],
                "chunks_processed": 0,
                "model_name": self.model_name,
            }

        chunk_summaries: List[str] = []
        total_chunks = len(chunks)

        for idx, chunk in enumerate(chunks):
            if cancel_check is not None:
                cancel_check()
            if status_callback:
                status_callback(f"Summarizing chunk {idx + 1}/{total_chunks}...")
            try:
                chunk_summary = self._generate_summary(
                    chunk,
                    tokenizer,
                    model,
                    min_new_tokens=min_length,
                    max_new_tokens=max_length,
                )
                chunk_summaries.append(clean_summary_artifacts(chunk_summary))
            except CancelledError:
                raise
            except Exception as exc:
                print(f"[Abstractive] Error summarizing chunk {idx}: {exc}")
                chunk_summaries.append(" ".join(chunk.split()[:50]))
            if cancel_check is not None:
                cancel_check()

        combined_summary = " ".join(s for s in chunk_summaries if s).strip()

        if len(chunks) > 1 and combined_summary:
            if cancel_check is not None:
                cancel_check()
            if status_callback:
                status_callback("Synthesizing combined chunk summaries...")
            try:
                synthesized = self._generate_summary(
                    combined_summary,
                    tokenizer,
                    model,
                    min_new_tokens=min_length,
                    max_new_tokens=max_length,
                )
                final_summary = clean_summary_artifacts(synthesized)
            except CancelledError:
                raise
            except Exception:
                final_summary = clean_summary_artifacts(combined_summary)
        else:
            final_summary = clean_summary_artifacts(combined_summary)

        return {
            "summary": final_summary,
            "chunk_summaries": chunk_summaries,
            "chunks_processed": len(chunks),
            "model_name": self.model_name,
        }
