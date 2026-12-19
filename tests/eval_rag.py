"""
RAG Evaluation Script for "Ask your meetings".
Reads a JSON file of [{question, expected_meeting_id, expected_keywords}],
computes retrieval Hit@1, Hit@3, Hit@5 and answer keyword match rate.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv

load_dotenv(BASE_DIR / ".env")

from src.config import CHROMA_DIR
from src.rag.store import answer_question, retrieve_chunks


def evaluate_rag_dataset(
    items: List[Dict[str, Any]],
    persist_dir: Optional[Path] = None,
    run_generation: bool = True,
) -> Dict[str, Any]:
    """Run retrieval at k=1,3,5 and optional answer keyword matching across an eval set."""
    total = len(items)
    if total == 0:
        raise ValueError("Evaluation dataset is empty.")

    hits = {1: 0, 3: 0, 5: 0}
    keyword_scores: List[float] = []
    details: List[Dict[str, Any]] = []

    for row in items:
        question = row["question"]
        expected_mid = str(row["expected_meeting_id"])
        expected_kws = [str(k).strip().lower() for k in (row.get("expected_keywords") or []) if str(k).strip()]

        retrieved = retrieve_chunks(question, meeting_id=None, top_k=5, persist_dir=persist_dir)
        retrieved_mids = [r["meeting_id"] for r in retrieved]

        h1 = expected_mid in retrieved_mids[:1]
        h3 = expected_mid in retrieved_mids[:3]
        h5 = expected_mid in retrieved_mids[:5]
        if h1:
            hits[1] += 1
        if h3:
            hits[3] += 1
        if h5:
            hits[5] += 1

        kw_match_rate = 0.0
        answer_text = ""
        if run_generation:
            res = answer_question(question, meeting_id=None, top_k=5, persist_dir=persist_dir)
            answer_text = res.get("answer", "")
            ans_lower = re.sub(r"\s+", " ", answer_text).lower()
            if expected_kws:
                matched = sum(
                    1 for kw in expected_kws if re.sub(r"\s+", " ", kw) in ans_lower
                )
                kw_match_rate = matched / len(expected_kws)
            else:
                kw_match_rate = 1.0
            keyword_scores.append(kw_match_rate)

        details.append(
            {
                "question": question,
                "expected_meeting_id": expected_mid,
                "top_retrieved_meeting_ids": retrieved_mids,
                "hit_at_1": h1,
                "hit_at_3": h3,
                "hit_at_5": h5,
                "keyword_match_rate": round(kw_match_rate, 4),
                "answer": answer_text,
            }
        )

    avg_kw_rate = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 0.0
    return {
        "total_questions": total,
        "hit_at_1": round(hits[1] / total, 4),
        "hit_at_3": round(hits[3] / total, 4),
        "hit_at_5": round(hits[5] / total, 4),
        "keyword_match_rate": round(avg_kw_rate, 4),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Brevora 'Ask your meetings' RAG pipeline.")
    parser.add_argument(
        "--eval-file",
        required=True,
        help="Path to JSON file containing [{question, expected_meeting_id, expected_keywords}].",
    )
    parser.add_argument(
        "--chroma-dir",
        default=str(CHROMA_DIR),
        help="Optional ChromaDB directory (defaults to data/chroma).",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate Hit@1/3/5 retrieval without calling Groq generation.",
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
    report = evaluate_rag_dataset(
        dataset,
        persist_dir=Path(args.chroma_dir),
        run_generation=not args.retrieval_only,
    )

    print("=== RAG Evaluation Report ===")
    print(f"Questions tested : {report['total_questions']}")
    print(f"Hit@1            : {report['hit_at_1'] * 100:.1f}%")
    print(f"Hit@3            : {report['hit_at_3'] * 100:.1f}%")
    print(f"Hit@5            : {report['hit_at_5'] * 100:.1f}%")
    if not args.retrieval_only:
        print(f"Keyword Match    : {report['keyword_match_rate'] * 100:.1f}%")
    print("\nPer-question breakdown:")
    for idx, d in enumerate(report["details"], start=1):
        print(
            f"  {idx}. {d['question']} | Hit@1={d['hit_at_1']} Hit@3={d['hit_at_3']} Hit@5={d['hit_at_5']}"
            + (f" | KW={d['keyword_match_rate']*100:.0f}%" if not args.retrieval_only else "")
        )


if __name__ == "__main__":
    main()
