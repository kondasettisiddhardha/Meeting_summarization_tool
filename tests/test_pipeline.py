"""
Unit and Integration Tests for MeetBrief.
Tests all NLP, evaluation, and export pipelines.
"""
import unittest
import os
import sys
import math
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.nlp.textrank import TextRankSummarizer
from src.nlp.action_extractor import ActionItemExtractor
from src.nlp.sentiment import MeetingSentimentAnalyzer
from src.nlp.keywords import KeywordExtractor
from src.evaluation.metrics import SummaryEvaluator
from src.export.report_generator import MeetingReportGenerator
from src.asr.diarizer import SpeakerDiarizer
from src.config import TEMP_DIR, SAMPLE_MEETINGS_DIR


class TestMeetBriefPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load sample meeting
        sample_path = SAMPLE_MEETINGS_DIR / "sprint_planning.txt"
        with open(sample_path, "r", encoding="utf-8") as f:
            cls.sample_text = f.read()

    def test_textrank_summarizer(self):
        summarizer = TextRankSummarizer()
        res = summarizer.summarize(self.sample_text, ratio=0.25, max_sentences=5)
        
        self.assertIn("summary", res)
        self.assertIn("selected_sentences", res)
        self.assertGreater(len(res["summary"]), 50)
        self.assertLessEqual(len(res["selected_sentences"]), 5)
        self.assertGreater(res["original_sentence_count"], res["summary_sentence_count"])
        print("\n[PASS] TextRank summary generated successfully.")

    def test_action_item_extractor(self):
        extractor = ActionItemExtractor()
        actions = extractor.extract_actions(self.sample_text)
        
        self.assertIsInstance(actions, list)
        self.assertGreater(len(actions), 0)
        # Check that fields exist
        for item in actions:
            self.assertIn("task", item)
            self.assertIn("assignee", item)
            self.assertIn("deadline", item)
        print(f"\n[PASS] ActionItemExtractor identified {len(actions)} actions.")

    def test_sentiment_analyzer(self):
        analyzer = MeetingSentimentAnalyzer()
        res = analyzer.analyze(self.sample_text)
        
        self.assertIn("overall_compound", res)
        self.assertIn("distribution", res)
        self.assertIn("timeline", res)
        self.assertIn("positive_pct", res["distribution"])
        self.assertGreater(len(res["timeline"]), 5)
        print(f"\n[PASS] Sentiment Analysis completed. Overall Tone: {res['overall_tone']}")

    def test_keyword_extractor(self):
        extractor = KeywordExtractor(top_n=10)
        kw = extractor.extract_keywords(self.sample_text)
        
        self.assertIsInstance(kw, list)
        self.assertGreater(len(kw), 3)
        self.assertIn("keyword", kw[0])
        self.assertIn("score", kw[0])
        print(f"\n[PASS] KeywordExtractor found {len(kw)} keywords: {[k['keyword'] for k in kw[:5]]}")

    def test_summary_evaluator(self):
        evaluator = SummaryEvaluator()
        
        # Test rouge
        cand = "Priya will deploy the quantized distil-whisper model pipeline to reduce latency."
        ref = self.sample_text
        scores = evaluator.compute_rouge(ref, cand)
        
        self.assertIn("rouge1", scores)
        self.assertIn("rougeL", scores)
        self.assertGreater(scores["rouge1"]["fmeasure"], 0.0)

        # Test readability
        readability = evaluator.calculate_readability(cand)
        self.assertIn("flesch_reading_ease", readability)
        self.assertIn("reading_level", readability)
        print(f"\n[PASS] SummaryEvaluator ROUGE-1 F1: {scores['rouge1']['fmeasure']}, Readability: {readability['flesch_reading_ease']}")

    def test_report_generator(self):
        pdf_path = str(TEMP_DIR / "test_report.pdf")
        docx_path = str(TEMP_DIR / "test_report.docx")

        actions = [
            {"task": "Prepare benchmark report", "assignee": "Priya", "deadline": "Wednesday", "priority": "High"},
            {"task": "Update FastAPI config", "assignee": "David", "deadline": "3:00 PM today", "priority": "High"}
        ]

        # Test PDF
        out_pdf = MeetingReportGenerator.generate_pdf(
            output_path=pdf_path,
            title="Sprint 14 Test MOM",
            executive_summary="This is an automated test executive summary for MeetBrief.",
            action_items=actions,
            metadata={"Chairperson": "Sarah Chen", "Date": "2026-10-24"}
        )
        self.assertTrue(os.path.exists(out_pdf))
        self.assertGreater(os.path.getsize(out_pdf), 1000)

        # Test DOCX
        out_docx = MeetingReportGenerator.generate_docx(
            output_path=docx_path,
            title="Sprint 14 Test MOM",
            executive_summary="This is an automated test executive summary for MeetBrief.",
            action_items=actions,
            metadata={"Chairperson": "Sarah Chen", "Date": "2026-10-24"}
        )
        self.assertTrue(os.path.exists(out_docx))
        self.assertGreater(os.path.getsize(out_docx), 1000)

        print("\n[PASS] ReportGenerator successfully created test PDF and DOCX.")

    def test_speaker_diarizer(self):
        # Test with synthetic pitch tensors
        import torch
        diarizer = SpeakerDiarizer()
        
        # Male pitch tensor (~120 Hz)
        t_male = torch.zeros(1, 16000)
        for i in range(16000):
            t_male[0, i] = 0.5 * math.sin(2 * math.pi * 120 * i / 16000)
        gender_m, pitch_m = diarizer.estimate_pitch_and_gender(t_male)
        self.assertEqual(gender_m, "M")
        self.assertAlmostEqual(pitch_m, 120.0, delta=10.0)

        # Female pitch tensor (~220 Hz)
        t_fem = torch.zeros(1, 16000)
        for i in range(16000):
            t_fem[0, i] = 0.5 * math.sin(2 * math.pi * 220 * i / 16000)
        gender_f, pitch_f = diarizer.estimate_pitch_and_gender(t_fem)
        self.assertEqual(gender_f, "F")
        self.assertAlmostEqual(pitch_f, 220.0, delta=10.0)
        print(f"\n[PASS] SpeakerDiarizer pitch & gender classifier passed: Male={pitch_m}Hz, Female={pitch_f}Hz.")


if __name__ == "__main__":
    import math
    unittest.main()
