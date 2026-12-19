"""
Academic Evaluation & Benchmarking Module.
Computes ROUGE-1, ROUGE-2, ROUGE-L, Compression Ratio, and Readability scores.
"""
from typing import Dict, Any, List, Optional
import re
import pandas as pd
from rouge_score import rouge_scorer


class SummaryEvaluator:
    """Evaluates summary quality using standard academic NLP metrics."""

    def __init__(self, metrics: Optional[List[str]] = None):
        if metrics is None:
            metrics = ["rouge1", "rouge2", "rougeL"]
        self.metrics = metrics
        self.scorer = rouge_scorer.RougeScorer(self.metrics, use_stemmer=True)

    @staticmethod
    def count_syllables(word: str) -> int:
        """Heuristic syllable counter for English words."""
        word = word.lower()
        if len(word) <= 3:
            return 1
        word = re.sub(r'(?:[^laeiouy]|ed|es|e)$', '', word)
        word = re.sub(r'^y', '', word)
        matches = re.findall(r'[aeiouy]{1,2}', word)
        return max(1, len(matches))

    @staticmethod
    def calculate_readability(text: str) -> Dict[str, Any]:
        """Calculates Flesch Reading Ease score and estimated grade level."""
        sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
        words = re.findall(r'\b[a-zA-Z]+\b', text)

        num_sentences = max(1, len(sentences))
        num_words = max(1, len(words))

        total_syllables = sum(SummaryEvaluator.count_syllables(w) for w in words)

        # Flesch Reading Ease formula
        fre = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (total_syllables / num_words)
        fre = max(0.0, min(100.0, round(fre, 1)))

        if fre >= 80:
            reading_level = "Easy (General Public)"
        elif fre >= 60:
            reading_level = "Standard (High School)"
        elif fre >= 40:
            reading_level = "Moderately Difficult (College)"
        else:
            reading_level = "Very Difficult (Academic/Technical)"

        return {
            "flesch_reading_ease": fre,
            "reading_level": reading_level,
            "total_words": num_words,
            "total_sentences": num_sentences
        }

    def compute_rouge(self, reference_text: str, candidate_text: str) -> Dict[str, Dict[str, float]]:
        """
        Compute ROUGE scores between reference and candidate texts.
        Returns precision, recall, and fmeasure for rouge1, rouge2, and rougeL.
        """
        if not reference_text.strip() or not candidate_text.strip():
            return {
                m: {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}
                for m in self.metrics
            }

        scores = self.scorer.score(reference_text, candidate_text)
        result = {}
        for m in self.metrics:
            score = scores[m]
            result[m] = {
                "precision": round(score.precision, 4),
                "recall": round(score.recall, 4),
                "fmeasure": round(score.fmeasure, 4),
            }
        return result

    def compare_engines(
        self,
        original_transcript: str,
        summaries: Dict[str, str],
        ground_truth_reference: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Compare multiple summarization engines (Extractive, Abstractive, LLM).
        Uses ground_truth_reference if provided, otherwise uses original_transcript as benchmark.
        """
        benchmark_target = ground_truth_reference.strip() if (ground_truth_reference and ground_truth_reference.strip()) else original_transcript

        orig_words = len(original_transcript.split())
        rows = []

        for engine_name, summary_text in summaries.items():
            if not summary_text:
                continue

            summary_words = len(summary_text.split())
            comp_ratio = round((1 - (summary_words / max(1, orig_words))) * 100, 1)
            comp_ratio = max(0.0, comp_ratio)

            rouge = self.compute_rouge(benchmark_target, summary_text)
            readability = self.calculate_readability(summary_text)

            rows.append({
                "Engine": engine_name,
                "Words": summary_words,
                "Compression Ratio (%)": comp_ratio,
                "ROUGE-1 F1": rouge["rouge1"]["fmeasure"],
                "ROUGE-2 F1": rouge["rouge2"]["fmeasure"],
                "ROUGE-L F1": rouge["rougeL"]["fmeasure"],
                "ROUGE-1 Recall": rouge["rouge1"]["recall"],
                "Flesch Reading Ease": readability["flesch_reading_ease"],
                "Reading Level": readability["reading_level"],
            })

        return pd.DataFrame(rows)


def count_transcript_words(transcript_text: str) -> int:
    """Count spoken transcript words, ignoring optional timestamp/speaker prefixes."""
    if not transcript_text or not transcript_text.strip():
        return 0
    cleaned = re.sub(r"(?m)^(?:\[[^\]]+\]\s*)?[^:\n]{1,40}:\s*", "", transcript_text)
    words = cleaned.split()
    return len(words) if words else len(transcript_text.split())


def compute_method_metrics(
    summary_text: str,
    transcript_word_count: int,
    processing_time_sec: float = 0.0,
    reference_summary: Optional[str] = None,
    evaluator: Optional[SummaryEvaluator] = None,
) -> Dict[str, Any]:
    """
    Compute per-method comparison metrics: summary word count, compression ratio
    (summary_words / transcript_words), processing time, and optional ROUGE-1/2/L F1.
    """
    clean_summary = (summary_text or "").strip()
    summary_words = len(clean_summary.split()) if clean_summary else 0
    base_words = max(0, int(transcript_word_count or 0))
    compression_ratio = round(summary_words / base_words, 4) if base_words > 0 else None

    clean_ref = (reference_summary or "").strip()
    rouge_1: Optional[float] = None
    rouge_2: Optional[float] = None
    rouge_l: Optional[float] = None
    if clean_ref and clean_summary:
        scorer = evaluator or SummaryEvaluator()
        scores = scorer.compute_rouge(clean_ref, clean_summary)
        rouge_1 = round(float(scores["rouge1"]["fmeasure"]), 4)
        rouge_2 = round(float(scores["rouge2"]["fmeasure"]), 4)
        rouge_l = round(float(scores["rougeL"]["fmeasure"]), 4)

    return {
        "processing_time_sec": round(float(processing_time_sec or 0.0), 3),
        "summary_word_count": summary_words,
        "compression_ratio": compression_ratio,
        "rouge_1": rouge_1,
        "rouge_2": rouge_2,
        "rouge_l": rouge_l,
    }


def evaluate_comparison_entries(
    comparison: Optional[Dict[str, Any]],
    transcript_word_count: int,
    reference_summary: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Attach or refresh evaluation metrics on every entry of a comparison dictionary."""
    if not comparison:
        return comparison

    scorer = SummaryEvaluator() if (reference_summary or "").strip() else None
    updated: Dict[str, Any] = {}
    for key, entry in comparison.items():
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        if item.get("error") or item.get("skipped"):
            item.update(
                {
                    "summary_word_count": 0,
                    "compression_ratio": None,
                    "rouge_1": None,
                    "rouge_2": None,
                    "rouge_l": None,
                }
            )
        else:
            metrics = compute_method_metrics(
                summary_text=item.get("overview", ""),
                transcript_word_count=transcript_word_count,
                processing_time_sec=item.get("processing_time_sec", 0.0),
                reference_summary=reference_summary,
                evaluator=scorer,
            )
            item.update(metrics)
        updated[key] = item
    return updated
