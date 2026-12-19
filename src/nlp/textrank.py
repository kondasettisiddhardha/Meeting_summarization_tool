"""
Multilingual TextRank Extractive Summarizer.
Splits sentences across English and non-English punctuation (।, ।, ?, !, .),
filters filler-only and very short utterances, embeds sentences via the shared
`paraphrase-multilingual-MiniLM-L12-v2` model, and ranks them with PageRank.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.nlp.embeddings import get_multilingual_embedder

try:
    from nltk.tokenize import sent_tokenize as _nltk_sent_tokenize
except Exception:  # pragma: no cover
    _nltk_sent_tokenize = None

logger = logging.getLogger("brevora.textrank")

SHORT_EXTRACTIVE_MSG = "Transcript too short for extractive ranking (fewer than 4 meaningful sentences)."

_FILLER_PHRASES = {
    "um", "uh", "ah", "er", "erm", "hmm", "mm", "mhm", "ok", "okay", "yeah", "yes",
    "no", "yep", "nope", "right", "sure", "well", "actually", "basically", "literally",
    "hello", "hi", "hey", "bye", "goodbye", "thanks", "thank you", "got it", "all right",
    "alright", "uh huh", "mm hmm", "you know", "i see", "makes sense",
    "हाँ", "जी", "जी हाँ", "नहीं", "ठीक", "ठीक है", "अच्छा", "हूँ", "उम", "तो",
    "मतलब", "धन्यवाद", "शुक्रिया", "नमस्ते", "नमस्कार", "ओके", "बिल्कुल",
}


class TextRankSummarizer:
    """Graph-based multilingual extractive summarizer using shared sentence embeddings + PageRank."""

    _TIMESTAMP_PREFIX_RE = re.compile(r"^\s*\[[^\]]+\]\s*")
    _SPEAKER_PREFIX_RE = re.compile(
        r"^\s*(?:Speaker\s*\d+|[A-Za-z][A-Za-z0-9_\s]{0,30}|M\d+|F\d+)\s*:\s*",
        re.IGNORECASE,
    )
    _MULTILINGUAL_SENT_SPLIT_RE = re.compile(r"(?<=[।\u0964\u06D4.!?])\s+")
    _NON_WORD_RE = re.compile(r"[^\w\s\u0900-\u097F\u0600-\u06FF\u0980-\u0DFF]")

    def __init__(self, damping_factor: float = 0.85, max_iter: int = 100, tol: float = 1e-4):
        self.damping_factor = damping_factor
        self.max_iter = max_iter
        self.tol = tol

    @classmethod
    def _strip_metadata_prefixes(cls, sentence: str) -> str:
        cleaned = cls._TIMESTAMP_PREFIX_RE.sub("", sentence or "").strip()
        cleaned = cls._SPEAKER_PREFIX_RE.sub("", cleaned).strip()
        return cleaned

    @classmethod
    def _is_filler_or_too_short(cls, sentence: str) -> bool:
        body = cls._strip_metadata_prefixes(sentence)
        if not body:
            return True
        lowered = body.lower().strip()
        if lowered in {"[unclear]", "[inaudible]", "[silence]", "unclear"}:
            return True
        normalized = cls._NON_WORD_RE.sub(" ", lowered)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if not normalized or normalized in _FILLER_PHRASES:
            return True
        words = normalized.split()
        if len(words) < 4 or len(normalized) < 12:
            return True
        return False

    def split_sentences(self, text: str) -> List[str]:
        """
        Language-aware splitter across ।, । (Devanagari danda), ۔ (Urdu), ?, !, and .
        Removes filler-only and very short (<4 words) sentences first.
        """
        lines = [line.strip() for line in (text or "").split("\n") if line.strip()]
        raw_candidates: List[str] = []

        for line in lines:
            parts = self._MULTILINGUAL_SENT_SPLIT_RE.split(line)
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                # Run NLTK sentence tokenizer if punkt is present for English abbreviations;
                # always preserve prior Indic/Arabic/punctuation splits.
                if _nltk_sent_tokenize is not None and part.isascii():
                    try:
                        sub_sents = _nltk_sent_tokenize(part)
                    except LookupError:
                        sub_sents = [part]
                else:
                    sub_sents = [part]
                for s in sub_sents:
                    clean_s = s.strip()
                    if clean_s:
                        raw_candidates.append(clean_s)

        filtered = [s for s in raw_candidates if not self._is_filler_or_too_short(s)]
        return filtered

    def clean_sentence_for_vectorizer(self, sentence: str) -> str:
        """Remove speaker/timestamp prefixes and punctuation while preserving Unicode letters & matras."""
        cleaned = self._strip_metadata_prefixes(sentence)
        cleaned = self._NON_WORD_RE.sub(" ", cleaned).lower()
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def _is_predominantly_english(sentences: List[str]) -> bool:
        sample = " ".join(sentences)
        alpha_chars = [ch for ch in sample if ch.isalpha()]
        if not alpha_chars:
            return True
        ascii_alpha = sum(1 for ch in alpha_chars if ch.isascii())
        return (ascii_alpha / len(alpha_chars)) >= 0.7

    def _build_tfidf_similarity_matrix(self, cleaned_sentences: List[str]) -> np.ndarray:
        stop_words = "english" if self._is_predominantly_english(cleaned_sentences) else None
        vectorizer = TfidfVectorizer(
            stop_words=stop_words,
            min_df=1,
            token_pattern=r"(?u)\S+",
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(cleaned_sentences)
            sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        except Exception:
            return np.eye(len(cleaned_sentences))
        np.fill_diagonal(sim, 0.0)
        return np.maximum(sim, 0.0)

    def build_similarity_matrix(self, sentences: List[str]) -> np.ndarray:
        """
        Compute sentence similarity matrix using shared multilingual embeddings
        (paraphrase-multilingual-MiniLM-L12-v2), falling back safely to TF-IDF if needed.
        """
        if len(sentences) <= 1:
            return np.ones((len(sentences), len(sentences)))

        cleaned_bodies = [self._strip_metadata_prefixes(s) or s for s in sentences]
        try:
            embedder = get_multilingual_embedder()
            vectors = embedder.encode(cleaned_bodies, normalize_embeddings=True)
            vectors = np.asarray(vectors, dtype=np.float32)
            sim_matrix = np.matmul(vectors, vectors.T)
            sim_matrix = np.nan_to_num(sim_matrix, nan=0.0)
            sim_matrix = np.maximum(sim_matrix, 0.0)
            np.fill_diagonal(sim_matrix, 0.0)
            return sim_matrix
        except Exception as exc:
            logger.warning("Multilingual embedder unavailable in TextRank (%s); using TF-IDF fallback.", exc)
            cleaned_tokens = [self.clean_sentence_for_vectorizer(s) for s in sentences]
            return self._build_tfidf_similarity_matrix(cleaned_tokens)

    def summarize(self, text: str, ratio: float = 0.25, max_sentences: int = 7) -> Dict[str, Any]:
        """
        Rank meaningful sentences using multilingual embedding centrality (PageRank)
        and return the top sentences in chronological order.
        For very short transcripts (< 4 meaningful sentences), returns a concise note
        instead of copying the transcript verbatim.
        """
        sentences = self.split_sentences(text)
        num_sentences = len(sentences)

        if num_sentences < 4:
            return {
                "summary": SHORT_EXTRACTIVE_MSG,
                "note": SHORT_EXTRACTIVE_MSG,
                "selected_sentences": [],
                "selected_items": [],
                "all_sentences_with_scores": [],
                "original_sentence_count": num_sentences,
                "summary_sentence_count": 0,
            }

        sim_matrix = self.build_similarity_matrix(sentences)
        nx_graph = nx.from_numpy_array(sim_matrix)
        try:
            scores = nx.pagerank(
                nx_graph,
                alpha=self.damping_factor,
                max_iter=self.max_iter,
                tol=self.tol,
            )
        except Exception:
            scores = nx.degree_centrality(nx_graph)

        ranked_items = [
            {"index": i, "sentence": sentences[i], "score": float(scores.get(i, 0.0))}
            for i in range(num_sentences)
        ]

        if num_sentences <= 4:
            target_count = max(1, min(2, num_sentences - 2))
        else:
            target_count = max(2, min(round(num_sentences * ratio) or 2, max_sentences, num_sentences - 1))

        top_ranked = sorted(ranked_items, key=lambda x: x["score"], reverse=True)[:target_count]
        chronological_items = sorted(top_ranked, key=lambda x: x["index"])
        summary_sentences = [item["sentence"] for item in chronological_items]
        summary_text = " ".join(summary_sentences)

        return {
            "summary": summary_text,
            "note": None,
            "selected_sentences": summary_sentences,
            "selected_items": chronological_items,
            "all_sentences_with_scores": sorted(ranked_items, key=lambda x: x["score"], reverse=True),
            "original_sentence_count": num_sentences,
            "summary_sentence_count": len(summary_sentences),
        }
