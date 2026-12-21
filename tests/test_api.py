"""
Tests for unified summarize(), dialogue-trained BART, speaker formatting,
artifact removal, short-transcript guard, SQLite migration, and empty-section PDF/DOCX skip.
"""
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend import db as backend_db
from backend.api import (
    FriendlyRateLimitError,
    _run_all_methods_comparison,
    _summarize_with_groq,
    app,
)
from src.evaluation.metrics import compute_method_metrics
from src.export.report_generator import MeetingReportGenerator
from src.nlp.abstractive import clean_summary_artifacts, format_speaker_turns
from src.nlp.summarizer import SHORT_TRANSCRIPT_MSG, summarize


class FakeRateLimitException(Exception):
    status_code = 429


class FakeGroqCompletions:
    def __init__(self, fail_times: int):
        self.calls = 0
        self.fail_times = fail_times

    def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise FakeRateLimitException("Error code: 429 - rate_limit_exceeded")

        class Msg:
            content = '{"title": "Test Sync", "overview": "Discussed launch.", "key_points": ["Launch ready"], "decisions": ["Ship Friday"], "action_items": [{"task": "Verify build", "owner": "Alex", "deadline": "Friday", "priority": "High"}]}'

        class Choice:
            message = Msg()

        class Resp:
            choices = [Choice()]

        return Resp()


class FakeGroqClient:
    def __init__(self, fail_times: int):
        self.chat = type("Chat", (), {"completions": FakeGroqCompletions(fail_times)})()


class TestBackendAPI(unittest.TestCase):
    def test_health_endpoint(self):
        with TestClient(app) as client:
            resp = client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "ok")

    def test_upload_rejects_invalid_extension(self):
        with TestClient(app) as client:
            resp = client.post(
                "/api/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
                data={"whisper_model": "base", "summarization_method": "llm"},
            )
            self.assertEqual(resp.status_code, 400)

    def test_upload_rejects_invalid_summarization_method(self):
        with TestClient(app) as client:
            resp = client.post(
                "/api/upload",
                files={"file": ("audio.wav", b"RIFF0000", "audio/wav")},
                data={"whisper_model": "base", "summarization_method": "invalid_algo"},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("summarization_method", resp.json()["detail"])

    def test_format_speaker_turns_and_artifact_cleanup(self):
        raw = "[00:00 -> 00:02] M1: Did you send in your application?\n[00:02 -> 00:04] F1: I finished it yesterday.\nM1: Great news."
        formatted = format_speaker_turns(raw)
        self.assertNotIn("M1", formatted)
        self.assertNotIn("F1", formatted)
        self.assertIn("Speaker 1: Did you send in your application?", formatted)
        self.assertIn("Speaker 2: I finished it yesterday.", formatted)

        cleaned = clean_summary_artifacts("Speaker 1 says that the application was sent, says Speaker 2.")
        self.assertNotIn("says Speaker", cleaned)
        self.assertNotIn("Speaker 1 says", cleaned)

    def test_bart_short_transcript_guard_and_groq_fallback(self):
        short_text = "M1: Hello.\nF1: Hi, did you send the file?\nM1: Yes, sent just now."
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with patch("src.nlp.summarizer.TransformerSummarizer") as mock_bart:
                res = summarize(short_text, method="bart")
                mock_bart.assert_not_called()
                self.assertIn(SHORT_TRANSCRIPT_MSG, res["overview"])
                self.assertEqual(res["key_points"], [])

        fake_client = FakeGroqClient(fail_times=0)
        with patch.dict(os.environ, {"GROQ_API_KEY": "fake-key"}, clear=False):
            with patch("groq.Groq", return_value=fake_client), patch("src.nlp.summarizer.TransformerSummarizer") as mock_bart:
                res = summarize(short_text, method="bart")
                mock_bart.assert_not_called()
                self.assertIn(SHORT_TRANSCRIPT_MSG, res["overview"])
                self.assertIn("Discussed launch.", res["overview"])
                self.assertEqual(res["engine"], "groq_short_fallback")

    def test_groq_429_retries_then_succeeds(self):
        fake_client = FakeGroqClient(fail_times=2)
        with patch("groq.Groq", return_value=fake_client), patch("src.nlp.summarizer.time.sleep") as mock_sleep:
            res = _summarize_with_groq("Alex: Ship Friday.", "fake-key")
            self.assertEqual(res["title"], "Test Sync")
            self.assertEqual(fake_client.chat.completions.calls, 3)
            self.assertEqual(mock_sleep.call_count, 2)

    def test_groq_429_persistent_raises_friendly_error(self):
        fake_client = FakeGroqClient(fail_times=5)
        with patch("groq.Groq", return_value=fake_client), patch("src.nlp.summarizer.time.sleep"):
            with self.assertRaises(FriendlyRateLimitError) as ctx:
                _summarize_with_groq("Alex: Ship Friday.", "fake-key")
            self.assertIn("429", str(ctx.exception))

    def test_export_skips_empty_sections(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            pdf_path = str(Path(tmpdir) / "empty_sections.pdf")
            docx_path = str(Path(tmpdir) / "empty_sections.docx")
            MeetingReportGenerator.generate_pdf(
                output_path=pdf_path,
                title="Empty Section Check",
                executive_summary="Only overview is present.",
                action_items=[],
                topics=[{"topic": "Key Points", "points": []}],
                decisions=[],
                summarization_method="BART (Local Abstractive)",
            )
            MeetingReportGenerator.generate_docx(
                output_path=docx_path,
                title="Empty Section Check",
                executive_summary="Only overview is present.",
                action_items=[],
                topics=[{"topic": "Key Points", "points": []}],
                decisions=[],
                summarization_method="BART (Local Abstractive)",
            )
            self.assertTrue(Path(pdf_path).exists())
            self.assertTrue(Path(docx_path).exists())

            from docx import Document as DocxReader
            doc = DocxReader(docx_path)
            all_text = "\n".join(p.text for p in doc.paragraphs)
            self.assertNotIn("Key Discussion Topics", all_text)
            self.assertNotIn("Key Decisions Agreed Upon", all_text)
            self.assertNotIn("Action Items & Deliverables", all_text)

    def test_safe_sqlite_migration_preserves_existing_rows(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            temp_db = Path(tmpdir) / "legacy.db"
            conn = sqlite3.connect(str(temp_db))
            conn.execute(
                """
                CREATE TABLE meetings (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration REAL NOT NULL DEFAULT 0.0,
                    language TEXT NOT NULL DEFAULT 'en',
                    whisper_model TEXT NOT NULL DEFAULT 'base',
                    summarizer_engine TEXT NOT NULL DEFAULT 'offline_nlp',
                    speaker_count INTEGER NOT NULL DEFAULT 0,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    segment_count INTEGER NOT NULL DEFAULT 0,
                    summary_json TEXT NOT NULL,
                    action_items_json TEXT NOT NULL,
                    segments_json TEXT NOT NULL,
                    speaker_talk_time_json TEXT NOT NULL,
                    raw_transcript TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO meetings VALUES (
                    'old123', 'Old Meeting', 'old.mp3', '2026-01-01T00:00:00Z',
                    42.0, 'en', 'base', 'offline_nlp', 2, 100, 5,
                    '{"overview": "Old summary"}', '[]', '[]', '[]', 'M1: Hi'
                )
                """
            )
            conn.commit()
            conn.close()

            orig_db_path = backend_db.DB_PATH
            try:
                backend_db.DB_PATH = temp_db
                backend_db.init_db()
                items = backend_db.list_meetings()
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0]["id"], "old123")
                self.assertEqual(items[0]["summarization_method"], "llm")
                detail = backend_db.get_meeting("old123")
                self.assertEqual(detail["summarization_method"], "llm")
                self.assertIsNone(detail["reference_summary"])
            finally:
                backend_db.DB_PATH = orig_db_path

    def test_comparison_metrics_rouge_persistence_and_export(self):
        quarterly = (
            BASE_DIR / "data" / "sample_meetings" / "quarterly_business_strategy.txt"
        ).read_text(encoding="utf-8")
        ref_summary = (
            "Q2 revenue grew 24% year-over-year to $4.2 million with $620,000 free cash flow. "
            "Daniel will deliver the Slack integration by September 15 and Google Workspace by October 10, "
            "while $350,000 goes to server expansion and $180,000 to GDPR compliance."
        )

        # Standalone metric check: without reference summary, ROUGE fields are None
        no_ref = compute_method_metrics(
            summary_text="Revenue grew 24 percent to 4.2 million dollars.",
            transcript_word_count=100,
            processing_time_sec=1.23,
            reference_summary="",
        )
        self.assertEqual(no_ref["summary_word_count"], 8)
        self.assertEqual(no_ref["compression_ratio"], 0.08)
        self.assertEqual(no_ref["processing_time_sec"], 1.23)
        self.assertIsNone(no_ref["rouge_1"])
        self.assertIsNone(no_ref["rouge_2"])
        self.assertIsNone(no_ref["rouge_l"])

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            temp_db = Path(tmpdir) / "compare_eval.db"
            orig_db_path = backend_db.DB_PATH
            orig_export_dir = BASE_DIR / "exports"
            try:
                backend_db.DB_PATH = temp_db
                backend_db.init_db()

                primary = summarize(quarterly, method="extractive")
                with patch(
                    "backend.api.summarize",
                    side_effect=lambda txt, method="llm", **kwargs: summarize(
                        txt, method="extractive", **kwargs
                    )
                    if method == "bart"
                    else summarize(txt, method=method, **kwargs),
                ):
                    comp = _run_all_methods_comparison(
                        quarterly,
                        primary,
                        transcript_word_count=len(quarterly.split()),
                        reference_summary=None,
                    )

                for m in ("llm", "bart", "extractive"):
                    self.assertIn("summary_word_count", comp[m])
                    self.assertIn("compression_ratio", comp[m])
                    self.assertGreater(comp[m]["summary_word_count"], 0)
                    self.assertGreater(comp[m]["compression_ratio"], 0)
                    self.assertIsNone(comp[m]["rouge_1"])

                backend_db.save_meeting(
                    {
                        "id": "cmp001",
                        "title": "Quarterly Strategy Compare",
                        "filename": "quarterly_business_strategy.txt",
                        "created_at": "2026-12-13T00:00:00Z",
                        "duration": 180.0,
                        "language": "en",
                        "whisper_model": "base",
                        "summarization_method": "llm",
                        "summarizer_engine": primary["engine"],
                        "speaker_count": 4,
                        "word_count": len(quarterly.split()),
                        "segment_count": 10,
                        "summary": {"overview": primary["overview"], "key_points": [], "decisions": []},
                        "action_items": [],
                        "segments": [],
                        "speaker_talk_time": [],
                        "comparison": comp,
                        "reference_summary": None,
                        "raw_transcript": quarterly,
                    }
                )

                with TestClient(app) as client:
                    resp = client.put(
                        "/api/meetings/cmp001/reference-summary",
                        json={"reference_summary": ref_summary},
                    )
                    self.assertEqual(resp.status_code, 200, resp.text)
                    data = resp.json()
                    self.assertEqual(data["reference_summary"], ref_summary)
                    self.assertIsNotNone(data["comparison"]["llm"]["rouge_1"])
                    self.assertIsNotNone(data["comparison"]["llm"]["rouge_2"])
                    self.assertIsNotNone(data["comparison"]["llm"]["rouge_l"])

                    # MOM exports must NOT contain comparison table; separate comparison exports MUST contain it
                    pdf_resp = client.get("/api/meetings/cmp001/export?format=pdf")
                    docx_resp = client.get("/api/meetings/cmp001/export?format=docx")
                    self.assertEqual(pdf_resp.status_code, 200)
                    self.assertTrue(pdf_resp.content.startswith(b"%PDF"))
                    self.assertEqual(docx_resp.status_code, 200)
                    self.assertTrue(docx_resp.content.startswith(b"PK"))

                    mom_docx = Path(tmpdir) / "mom.docx"
                    mom_docx.write_bytes(docx_resp.content)
                    from docx import Document as DocxReader

                    mom_doc = DocxReader(str(mom_docx))
                    self.assertNotIn("Method Comparison Metrics", [p.text for p in mom_doc.paragraphs])

                    cmp_pdf_resp = client.get("/api/meetings/cmp001/export?format=pdf&report_type=comparison")
                    cmp_docx_resp = client.get("/api/meetings/cmp001/export?format=docx&report_type=comparison")
                    self.assertEqual(cmp_pdf_resp.status_code, 200)
                    self.assertTrue(cmp_pdf_resp.content.startswith(b"%PDF"))
                    self.assertEqual(cmp_docx_resp.status_code, 200)
                    self.assertTrue(cmp_docx_resp.content.startswith(b"PK"))

                    docx_out = Path(tmpdir) / "cmp.docx"
                    docx_out.write_bytes(cmp_docx_resp.content)
                    doc = DocxReader(str(docx_out))
                    headings = [p.text for p in doc.paragraphs]
                    self.assertIn("Method Comparison Metrics", headings)
                    self.assertTrue(
                        any("ROUGE-1" in cell.text for t in doc.tables for row in t.rows for cell in row.cells)
                    )

                    # Clearing reference summary clears ROUGE metrics
                    cleared = client.put(
                        "/api/meetings/cmp001/reference-summary",
                        json={"reference_summary": ""},
                    )
                    self.assertEqual(cleared.status_code, 200)
                    self.assertIsNone(cleared.json()["reference_summary"])
                    self.assertIsNone(cleared.json()["comparison"]["llm"]["rouge_1"])
            finally:
                backend_db.DB_PATH = orig_db_path
                for f in orig_export_dir.glob("MOM_Quarterly_Strategy_Compare_cmp001.*"):
                    f.unlink(missing_ok=True)

    def test_all_summarization_methods_on_sample_meeting(self):
        sample_file = BASE_DIR / "data" / "sample_meetings" / "sprint_planning.txt"
        transcript = sample_file.read_text(encoding="utf-8")

        ext_res = summarize(transcript, method="extractive")
        self.assertTrue(len(ext_res["overview"]) > 30)
        self.assertEqual(ext_res["key_points"], [])
        self.assertFalse(ext_res["decisions_available"])
        self.assertFalse(ext_res["action_items_available"])

        bart_res = summarize(transcript, method="bart")
        self.assertEqual(bart_res["engine"], "philschmid/bart-large-cnn-samsum")
        self.assertTrue(len(bart_res["overview"]) > 20)
        self.assertEqual(bart_res["key_points"], [])
        self.assertFalse(bart_res["decisions_available"])
        self.assertFalse(bart_res["action_items_available"])

        llm_res = summarize(transcript, method="llm")
        self.assertTrue(len(llm_res["overview"]) > 20)
        self.assertTrue(llm_res["decisions_available"])
        self.assertTrue(llm_res["action_items_available"])

    def test_diarizer_auto_merge_neutral_labels_and_consistency(self):
        import numpy as np
        from backend.api import _compute_speaker_talk_time
        from src.asr.diarizer import SpeakerDiarizer

        # 3 speakers: SPK_A (12s), SPK_B (10s, orthogonal), SPK_C (1.5s minor < 3s, similar to SPK_A),
        # plus SPK_D (6s, cos > 0.75 with SPK_B) -> should merge into 2 speakers!
        turns = [
            (0.0, 6.0, "SPK_A"),
            (6.0, 11.0, "SPK_B"),
            (11.0, 12.5, "SPK_C"),
            (12.5, 18.5, "SPK_D"),
            (18.5, 24.5, "SPK_A"),
            (24.5, 29.5, "SPK_B"),
        ]
        embs = {
            "SPK_A": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "SPK_B": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "SPK_C": np.array([0.96, 0.28, 0.0], dtype=np.float32),
            "SPK_D": np.array([0.0, 0.96, 0.28], dtype=np.float32),  # cos(B, D) = 0.96 > 0.75
        }
        merged_turns, _ = SpeakerDiarizer._merge_speakers_auto(turns, embs)
        unique_merged = {spk for _, _, spk in merged_turns}
        self.assertEqual(len(unique_merged), 2)

        whisper_segs = [
            {"id": 0, "start": 0.0, "end": 6.0, "start_str": "00:00", "end_str": "00:06", "text": "Hello."},
            {"id": 1, "start": 6.0, "end": 11.0, "start_str": "00:06", "end_str": "00:11", "text": "Hi there."},
            {"id": 2, "start": 11.0, "end": 12.5, "start_str": "00:11", "end_str": "00:12", "text": "Right."},
            {"id": 3, "start": 12.5, "end": 18.5, "start_str": "00:12", "end_str": "00:18", "text": "Continuing."},
            {"id": 4, "start": 18.5, "end": 24.5, "start_str": "00:18", "end_str": "00:24", "text": "Thanks."},
        ]
        consolidated = SpeakerDiarizer._assign_and_consolidate_segments(whisper_segs, merged_turns)
        # Consecutive SPK_B + SPK_D segments (id 1 and 3, Wait: id 2 merged into SPK_A!)
        self.assertEqual(consolidated["total_speakers"], 2)
        labels = [s["speaker"] for s in consolidated["segments"]]
        self.assertTrue(all(l in {"Speaker 1", "Speaker 2"} for l in labels))
        self.assertTrue(all("gender" not in s for s in consolidated["segments"]))
        talk_time = _compute_speaker_talk_time(consolidated["segments"], consolidated["speakers"])
        self.assertEqual(len(talk_time), consolidated["total_speakers"])
        self.assertTrue(all("gender" not in row for row in talk_time))

    def test_rag_index_ask_delete_and_rate_limit(self):
        from src.rag import store as rag_store

        class FakeRagGroqCompletions:
            def __init__(self, fail_times: int = 0, answer_text: str = "Trivy container scanning will be integrated by Alex."):
                self.calls = 0
                self.fail_times = fail_times
                self.answer_text = answer_text

            def create(self, **kwargs):
                self.calls += 1
                if self.calls <= self.fail_times:
                    raise FakeRateLimitException("Error code: 429 - rate_limit_exceeded")

                class Msg:
                    content = self.answer_text

                class Choice:
                    message = Msg()

                class Resp:
                    choices = [Choice()]

                return Resp()

        class FakeRagGroqClient:
            def __init__(self, fail_times: int = 0, answer_text: str = "Trivy container scanning will be integrated by Alex."):
                self.chat = type(
                    "Chat", (), {"completions": FakeRagGroqCompletions(fail_times, answer_text)}
                )()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp_path = Path(tmpdir)
            temp_db = tmp_path / "rag_test.db"
            temp_chroma = tmp_path / "chroma"
            orig_db_path = backend_db.DB_PATH
            orig_chroma_dir = rag_store.CHROMA_DIR
            try:
                backend_db.DB_PATH = temp_db
                rag_store.CHROMA_DIR = temp_chroma
                backend_db.init_db()

                sample_dir = BASE_DIR / "data" / "sample_meetings"
                for idx, fname in enumerate(["sprint_planning.txt", "quarterly_business_strategy.txt"]):
                    raw_txt = (sample_dir / fname).read_text(encoding="utf-8")
                    backend_db.save_meeting(
                        {
                            "id": f"rag_{idx}",
                            "title": fname.replace(".txt", "").replace("_", " ").title(),
                            "filename": fname,
                            "created_at": "2026-12-13T00:00:00Z",
                            "duration": 120.0,
                            "language": "en",
                            "whisper_model": "base",
                            "summarization_method": "llm",
                            "summarizer_engine": "groq",
                            "speaker_count": 3,
                            "word_count": len(raw_txt.split()),
                            "segment_count": 0,
                            "summary": {"overview": "Summary", "key_points": [], "decisions": []},
                            "action_items": [],
                            "segments": [],
                            "speaker_talk_time": [],
                            "raw_transcript": raw_txt,
                        }
                    )

                with TestClient(app) as client:
                    status_before = client.get("/api/rag/status").json()
                    self.assertEqual(status_before["indexed_meetings_count"], 0)
                    self.assertEqual(status_before["unindexed_count"], 2)

                    idx_res = client.post("/api/rag/index").json()
                    self.assertEqual(idx_res["indexed_meetings"], 2)
                    self.assertGreater(idx_res["total_chunks_added"], 0)

                    status_after = client.get("/api/rag/status").json()
                    self.assertEqual(status_after["indexed_meetings_count"], 2)
                    self.assertEqual(status_after["unindexed_count"], 0)

                    fake_rag = FakeRagGroqClient(fail_times=1)
                    with patch.dict(os.environ, {"GROQ_API_KEY": "fake-key"}, clear=False):
                        with patch("groq.Groq", return_value=fake_rag), patch("src.rag.store.time.sleep"):
                            ask_resp = client.post(
                                "/api/ask",
                                json={"question": "Who is configuring Trivy container scanning?", "meeting_id": "rag_0"},
                            )
                            self.assertEqual(ask_resp.status_code, 200, ask_resp.text)
                            body = ask_resp.json()
                            self.assertIn("Alex", body["answer"])
                            self.assertTrue(len(body["sources"]) >= 1)
                            self.assertTrue(all(s["meeting_id"] == "rag_0" for s in body["sources"]))
                            self.assertEqual(fake_rag.chat.completions.calls, 2)

                    # Delete one meeting and ensure its ChromaDB chunks are also deleted
                    del_resp = client.delete("/api/meetings/rag_0")
                    self.assertEqual(del_resp.status_code, 200)
                    after_del = client.get("/api/rag/status").json()
                    self.assertEqual(after_del["indexed_meetings_count"], 1)
                    self.assertNotIn("rag_0", after_del["indexed_meeting_ids"])
            finally:
                backend_db.DB_PATH = orig_db_path
                rag_store.CHROMA_DIR = orig_chroma_dir
                rag_store._CHROMA_CLIENTS.pop(str(temp_chroma.resolve()), None)

    def test_multilingual_textrank_splits_danda_and_avoids_raw_dump(self):
        from src.nlp.textrank import TextRankSummarizer

        hindi_transcript = (
            "Speaker 1: आज की बैठक में हमने नई परियोजना की समय-सीमा तय की।\n"
            "Speaker 2: सबसे पहले डेटाबेस माइग्रेशन शुक्रवार तक पूरा किया जाएगा।\n"
            "Speaker 1: उसके बाद सुरक्षा ऑडिट अगले सोमवार को शुरू होगा।\n"
            "Speaker 2: टीम ने उत्पादन परिनियोजन के लिए मंगलवार की तारीख तय की है।"
        )
        tr = TextRankSummarizer()
        sents = tr.split_sentences(hindi_transcript)
        self.assertEqual(len(sents), 4)
        res = tr.summarize(hindi_transcript, ratio=0.35, max_sentences=3)
        self.assertTrue(len(res["summary"]) > 0)
        self.assertLess(len(res["selected_sentences"]), len(sents))

        # Single long block should still condense instead of dumping raw transcript unchanged
        one_liner = "Speaker 1: " + " ".join(["योजना"] * 35) + "।"
        one_res = tr.summarize(one_liner)
        self.assertNotEqual(one_res["summary"], one_liner)

    def test_whisper_mixed_script_filter_and_hindi_prompt(self):
        from src.asr.transcriber import (
            HINDI_DEVANAGARI_PROMPT,
            _is_hallucinated_or_mixed_segment,
            _segment_script_matches_language,
        )

        self.assertTrue(any("\u0900" <= ch <= "\u097f" for ch in HINDI_DEVANAGARI_PROMPT))
        self.assertTrue(_segment_script_matches_language("यह हिंदी बातचीत है।", "hi"))
        self.assertFalse(_segment_script_matches_language("یہ اردو عبارت ہے", "hi"))
        self.assertFalse(_segment_script_matches_language("Hallucinated English intro", "hi"))
        # Mixed CJK + Cyrillic + Latin garbage segment must be filtered as unclear
        self.assertTrue(
            _is_hallucinated_or_mixed_segment(
                "Hello दुनिया Мир 世界",
                target_lang="hi",
                no_speech_prob=0.1,
                avg_logprob=-0.3,
            )
        )
        # Valid Hindi + few English technical words must be kept
        self.assertFalse(
            _is_hallucinated_or_mixed_segment(
                "आज हम API और डेटाबेस पर चर्चा करेंगे।",
                target_lang="hi",
                no_speech_prob=0.1,
                avg_logprob=-0.3,
            )
        )
        # Very low confidence + high no_speech_prob must be filtered
        self.assertTrue(
            _is_hallucinated_or_mixed_segment(
                "कुछ अस्पष्ट शब्द",
                target_lang="hi",
                no_speech_prob=0.85,
                avg_logprob=-1.8,
            )
        )

    def test_pdf_and_docx_unicode_hindi_and_urdu_rtl(self):
        import zipfile
        from pypdf import PdfReader

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            pdf_hi = Path(tmpdir) / "hindi.pdf"
            docx_hi = Path(tmpdir) / "hindi.docx"
            pdf_ur = Path(tmpdir) / "urdu.pdf"
            docx_ur = Path(tmpdir) / "urdu.docx"
            pdf_en = Path(tmpdir) / "english.pdf"

            MeetingReportGenerator.generate_pdf(
                output_path=str(pdf_hi),
                title="परियोजना समीक्षा बैठक",
                executive_summary="टीम ने शुक्रवार तक डेटाबेस माइग्रेशन पूरा करने का निर्णय लिया।",
                action_items=[{"task": "रिपोर्ट भेजें", "assignee": "रोहन", "deadline": "शुक्रवार", "priority": "High"}],
                decisions=["अगले सप्ताह लॉन्च करें"],
                language="hi",
            )
            MeetingReportGenerator.generate_docx(
                output_path=str(docx_hi),
                title="परियोजना समीक्षा बैठक",
                executive_summary="टीम ने शुक्रवार तक डेटाबेस माइग्रेशन पूरा करने का निर्णय लिया।",
                action_items=[{"task": "रिपोर्ट भेजें", "assignee": "रोहन", "deadline": "शुक्रवार", "priority": "High"}],
                decisions=["अगले सप्ताह लॉन्च करें"],
                language="hi",
            )
            MeetingReportGenerator.generate_pdf(
                output_path=str(pdf_ur),
                title="پروجیکٹ میٹنگ کا خلاصہ",
                executive_summary="ٹیم نے جمعہ تک کام مکمل کرنے کا فیصلہ کیا ہے۔",
                action_items=[],
                decisions=["اگلے ہفتے لانچ ہوگا"],
                language="ur",
            )
            MeetingReportGenerator.generate_docx(
                output_path=str(docx_ur),
                title="پروجیکٹ میٹنگ کا خلاصہ",
                executive_summary="ٹیم نے جمعہ تک کام مکمل کرنے کا فیصلہ کیا ہے۔",
                action_items=[],
                language="ur",
            )
            MeetingReportGenerator.generate_pdf(
                output_path=str(pdf_en),
                title="Weekly Sync",
                executive_summary="Reviewed sprint milestones and deliverables.",
                action_items=[],
                language="en",
            )

            for f in (pdf_hi, docx_hi, pdf_ur, docx_ur, pdf_en):
                self.assertTrue(f.exists())
                self.assertGreater(f.stat().st_size, 1500)

            # Confirm Chromium embedded Noto fonts and Devanagari/English extraction
            hi_reader = PdfReader(str(pdf_hi))
            self.assertIn("डेटाबेस", hi_reader.pages[0].extract_text())
            ur_reader = PdfReader(str(pdf_ur))
            self.assertNotIn("Action Items", ur_reader.pages[0].extract_text())
            en_reader = PdfReader(str(pdf_en))
            self.assertIn("Weekly Sync", en_reader.pages[0].extract_text())

            # Confirm python-docx wrote both normal (ascii/hAnsi) and cs font attributes + Urdu RTL
            with zipfile.ZipFile(docx_hi) as zhi:
                xml_hi = zhi.read("word/document.xml").decode("utf-8")
                self.assertIn('w:ascii="Noto Sans Devanagari"', xml_hi)
                self.assertIn('w:hAnsi="Noto Sans Devanagari"', xml_hi)
                self.assertIn('w:cs="Noto Sans Devanagari"', xml_hi)

            with zipfile.ZipFile(docx_ur) as zur:
                xml_ur = zur.read("word/document.xml").decode("utf-8")
                self.assertIn('w:ascii="Noto Naskh Arabic"', xml_ur)
                self.assertIn('w:cs="Noto Naskh Arabic"', xml_ur)
                self.assertIn("<w:bidi/>", xml_ur)
                self.assertIn("<w:rtl/>", xml_ur)

    def test_restructured_mom_sections_speaker_rename_and_dedup(self):
        from docx import Document as DocxReader
        from pypdf import PdfReader

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            temp_db = Path(tmpdir) / "spk.db"
            orig_db_path = backend_db.DB_PATH
            orig_export_dir = BASE_DIR / "exports"
            try:
                backend_db.DB_PATH = temp_db
                backend_db.init_db()
                backend_db.save_meeting(
                    {
                        "id": "mom99",
                        "title": "Architecture Review",
                        "filename": "secret_internal_recording.mp3",
                        "created_at": "2026-12-13T18:00:00Z",
                        "duration": 125.0,
                        "language": "en",
                        "whisper_model": "small",
                        "summarization_method": "llm",
                        "summarizer_engine": "groq",
                        "speaker_count": 2,
                        "word_count": 320,
                        "segment_count": 2,
                        "summary": {
                            "overview": "Finalized the API rollout timeline.",
                            "key_points": [
                                "Finalized the API rollout timeline.",  # Must be deduplicated!
                                "Migrated PostgreSQL connection pool to PgBouncer.",
                            ],
                            "decisions": ["Launch API on Monday"],
                            "open_questions": ["Confirm Redis memory quota"],
                            "processing_time_sec": 1.85,
                        },
                        "action_items": [
                            {"task": "Configure PgBouncer", "owner": "Speaker 1", "deadline": "Friday", "status": "In Progress"}
                        ],
                        "segments": [
                            {"id": 0, "start": 0.0, "end": 12.0, "start_str": "00:00", "end_str": "00:12", "speaker": "Speaker 1", "text": "We migrated PostgreSQL connection pool to PgBouncer."},
                            {"id": 1, "start": 12.0, "end": 25.0, "start_str": "00:12", "end_str": "00:25", "speaker": "Speaker 2", "text": "Confirmed Monday launch."},
                        ],
                        "speaker_talk_time": [
                            {"speaker": "Speaker 1", "seconds": 75.0, "percentage": 60.0},
                            {"speaker": "Speaker 2", "seconds": 50.0, "percentage": 40.0},
                        ],
                        "raw_transcript": "Speaker 1: We migrated PostgreSQL...",
                    }
                )

                with TestClient(app) as client:
                    # Rename Speaker 1 -> Priya Nair
                    rn = client.put("/api/meetings/mom99/speakers", json={"speaker_names": {"Speaker 1": "Priya Nair"}})
                    self.assertEqual(rn.status_code, 200)
                    self.assertEqual(rn.json()["speaker_names"], {"Speaker 1": "Priya Nair"})

                    # 1. Default MOM export omits transcript and technical details -> stays short (1 page)
                    pdf_resp = client.get("/api/meetings/mom99/export?format=pdf")
                    docx_resp = client.get("/api/meetings/mom99/export?format=docx")
                    self.assertEqual(pdf_resp.status_code, 200)
                    self.assertEqual(docx_resp.status_code, 200)

                    pdf_file = Path(tmpdir) / "mom99.pdf"
                    docx_file = Path(tmpdir) / "mom99.docx"
                    pdf_file.write_bytes(pdf_resp.content)
                    docx_file.write_bytes(docx_resp.content)

                    import unicodedata

                    reader = PdfReader(str(pdf_file))
                    self.assertLessEqual(len(reader.pages), 2)
                    full_pdf_text = unicodedata.normalize(
                        "NFKC", "\n".join(pg.extract_text() for pg in reader.pages)
                    )
                    self.assertNotIn("secret_internal_recording.mp3", full_pdf_text)
                    self.assertNotIn("Word Count", full_pdf_text)
                    self.assertNotIn("Not available for this method", full_pdf_text)
                    self.assertNotIn("Transcript Appendix", full_pdf_text)
                    self.assertNotIn("Technical Details", full_pdf_text)
                    self.assertIn("Priya Nair", full_pdf_text)
                    self.assertIn("PgBouncer", full_pdf_text)
                    self.assertIn("Confirm Redis memory quota", full_pdf_text)
                    self.assertIn("Generated by BREVORA", full_pdf_text)

                    doc = DocxReader(str(docx_file))
                    headings = [p.text for p in doc.paragraphs if p.text.strip()]
                    self.assertIn("Participants", headings)
                    self.assertIn("Executive Summary", headings)
                    self.assertIn("Key Decisions", headings)
                    self.assertIn("Action Items", headings)
                    self.assertIn("Discussion Topics", headings)
                    self.assertIn("Open Questions / Risks", headings)
                    self.assertNotIn("Transcript Appendix", headings)
                    act_headers = [c.text for c in doc.tables[1].rows[0].cells]
                    self.assertEqual(act_headers, ["Task", "Owner", "Deadline", "Status"])

                    # 2. Including transcript + technical details puts compact appendix on a new page
                    pdf_full_resp = client.get(
                        "/api/meetings/mom99/export?format=pdf&include_transcript=true&include_technical_details=true"
                    )
                    self.assertEqual(pdf_full_resp.status_code, 200)
                    pdf_full_file = Path(tmpdir) / "mom99_full.pdf"
                    pdf_full_file.write_bytes(pdf_full_resp.content)
                    reader_full = PdfReader(str(pdf_full_file))
                    self.assertGreaterEqual(len(reader_full.pages), 2)
                    page2_txt = unicodedata.normalize("NFKC", reader_full.pages[-1].extract_text())
                    self.assertIn("Transcript Appendix", page2_txt)
                    self.assertIn("Technical Details:", page2_txt)
            finally:
                backend_db.DB_PATH = orig_db_path
                for f in orig_export_dir.glob("*mom99.*"):
                    f.unlink(missing_ok=True)

    def test_ten_minute_export_page_counts_and_transcript_only(self):
        import unicodedata
        from docx import Document as DocxReader
        from pypdf import PdfReader

        # Construct a realistic 10-minute (600s) multi-speaker meeting with consecutive turns & fillers
        segments = []
        for idx in range(60):
            start = idx * 10
            end = start + 9
            spk = "Speaker 1" if (idx // 3) % 2 == 0 else "Speaker 2"
            if idx % 10 == 1:
                txt = "Um."
            elif idx % 10 == 4:
                txt = "Yeah, okay."
            else:
                txt = (
                    f"Segment {idx + 1}: We reviewed quarterly latency budgets, rollout milestones, "
                    "database connection pooling metrics, and deployment readiness checklists for the release."
                )
            segments.append(
                {
                    "id": idx,
                    "start": float(start),
                    "end": float(end),
                    "start_str": f"{start // 60:02d}:{start % 60:02d}",
                    "end_str": f"{end // 60:02d}:{end % 60:02d}",
                    "speaker": spk,
                    "text": txt,
                }
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            temp_db = Path(tmpdir) / "tenmin.db"
            orig_db_path = backend_db.DB_PATH
            orig_export_dir = BASE_DIR / "exports"
            try:
                backend_db.DB_PATH = temp_db
                backend_db.init_db()
                backend_db.save_meeting(
                    {
                        "id": "ten10m",
                        "title": "Ten Minute Reliability Sync",
                        "filename": "ten_min_sync.mp3",
                        "created_at": "2026-12-14T09:00:00Z",
                        "duration": 600.0,
                        "language": "en",
                        "whisper_model": "small",
                        "summarization_method": "llm",
                        "summarizer_engine": "groq",
                        "speaker_count": 2,
                        "word_count": 1200,
                        "segment_count": len(segments),
                        "summary": {
                            "overview": "Reviewed quarterly latency targets and release deployment readiness.",
                            "key_points": ["Database connection pooling reduced p99 latency by 18%."],
                            "decisions": ["Proceed with canary deployment on Tuesday."],
                            "processing_time_sec": 2.1,
                        },
                        "action_items": [
                            {"task": "Deploy canary build", "owner": "Speaker 1", "deadline": "Tuesday", "status": "Open"}
                        ],
                        "segments": segments,
                        "speaker_talk_time": [
                            {"speaker": "Speaker 1", "seconds": 330.0, "percentage": 55.0},
                            {"speaker": "Speaker 2", "seconds": 270.0, "percentage": 45.0},
                        ],
                        "speaker_names": {"Speaker 1": "Priya Nair", "Speaker 2": "Marcus Cole"},
                        "raw_transcript": "Ten minute sample",
                    }
                )

                with TestClient(app) as client:
                    # Default export: short 1-2 pages without transcript or technical details
                    default_pdf = client.get("/api/meetings/ten10m/export?format=pdf")
                    self.assertEqual(default_pdf.status_code, 200)
                    p_def = Path(tmpdir) / "ten_default.pdf"
                    p_def.write_bytes(default_pdf.content)
                    r_def = PdfReader(str(p_def))
                    self.assertLessEqual(len(r_def.pages), 2)
                    txt_def = unicodedata.normalize("NFKC", "\n".join(pg.extract_text() for pg in r_def.pages))
                    self.assertNotIn("Transcript Appendix", txt_def)
                    self.assertNotIn("Technical Details", txt_def)
                    self.assertIn("Priya Nair", txt_def)

                    # Export with transcript included: appendix starts on a new page, compact & merged
                    with_tr_pdf = client.get(
                        "/api/meetings/ten10m/export?format=pdf&include_transcript=true"
                    )
                    self.assertEqual(with_tr_pdf.status_code, 200)
                    p_tr = Path(tmpdir) / "ten_with_tr.pdf"
                    p_tr.write_bytes(with_tr_pdf.content)
                    r_tr = PdfReader(str(p_tr))
                    self.assertGreater(len(r_tr.pages), len(r_def.pages))
                    page1_tr = unicodedata.normalize("NFKC", r_tr.pages[0].extract_text())
                    page2_tr = unicodedata.normalize("NFKC", r_tr.pages[1].extract_text())
                    self.assertNotIn("Transcript Appendix", page1_tr)
                    self.assertIn("Transcript Appendix", page2_tr)
                    all_tr = unicodedata.normalize("NFKC", "\n".join(pg.extract_text() for pg in r_tr.pages))
                    # Filler-only lines ("Um.", "Yeah, okay.") skipped; consecutive speaker lines merged (only ~20 blocks vs 60)
                    self.assertNotIn("Um.", all_tr)
                    self.assertNotIn("Yeah, okay.", all_tr)
                    self.assertIn("Marcus Cole:", all_tr)
                    self.assertNotIn("[00:10]", all_tr)  # Merged into Speaker 1 paragraph [00:00]

                    # Separate "Download transcript" endpoint in PDF, DOCX, and TXT
                    t_pdf = client.get("/api/meetings/ten10m/export?format=pdf&report_type=transcript")
                    t_docx = client.get("/api/meetings/ten10m/export?format=docx&report_type=transcript")
                    t_txt = client.get("/api/meetings/ten10m/export?format=txt&report_type=transcript")
                    self.assertEqual(t_pdf.status_code, 200)
                    self.assertTrue(t_pdf.content.startswith(b"%PDF"))
                    self.assertEqual(t_docx.status_code, 200)
                    self.assertTrue(t_docx.content.startswith(b"PK"))
                    self.assertEqual(t_txt.status_code, 200)
                    txt_body = t_txt.content.decode("utf-8")
                    self.assertIn("Priya Nair:", txt_body)
                    self.assertIn("Marcus Cole:", txt_body)
                    self.assertIn("[00:00 ->", txt_body)
                    self.assertNotIn("Executive Summary", txt_body)
            finally:
                backend_db.DB_PATH = orig_db_path
                for f in orig_export_dir.glob("*ten10m.*"):
                    f.unlink(missing_ok=True)

    def test_rag_multilingual_config_and_language_groq_prompt(self):
        from src.config import RAG_EMBEDDING_MODEL
        from src.rag import store as rag_store

        self.assertEqual(RAG_EMBEDDING_MODEL, "paraphrase-multilingual-MiniLM-L12-v2")
        tokens = rag_store._tokenize_keywords("बैठक में डेटाबेस माइग्रेशन पर क्या निर्णय हुआ?")
        self.assertIn("बैठक", tokens)
        self.assertIn("डेटाबेस", tokens)

        captured_prompts = []

        class CaptureGroqClient:
            def __init__(self):
                outer = self

                class Completions:
                    def create(self, **kwargs):
                        outer_msgs = kwargs.get("messages") or []
                        captured_prompts.append(outer_msgs[-1]["content"])

                        class Msg:
                            content = '{"title": "बैठक", "overview": "सारांश", "key_points": ["बिंदु 1"], "decisions": [], "action_items": []}'

                        class Choice:
                            message = Msg()

                        class Resp:
                            choices = [Choice()]

                        return Resp()

                self.chat = type("Chat", (), {"completions": Completions()})()

        with patch.dict(os.environ, {"GROQ_API_KEY": "fake-key"}, clear=False):
            with patch("groq.Groq", return_value=CaptureGroqClient()):
                res_same = summarize("Speaker 1: आज बैठक शुरू हुई।", method="llm", language="hi", output_language="same")
                self.assertEqual(res_same["overview"], "सारांश")
                self.assertIn("Hindi", captured_prompts[0])

                summarize("Speaker 1: आज बैठक शुरू हुई।", method="llm", language="hi", output_language="en")
                self.assertIn("clear English", captured_prompts[1])

    def test_upload_validates_output_language(self):
        with TestClient(app) as client:
            resp = client.post(
                "/api/upload",
                files={"file": ("audio.wav", b"RIFF0000", "audio/wav")},
                data={
                    "whisper_model": "small",
                    "language": "hi",
                    "output_language": "invalid_lang",
                    "summarization_method": "llm",
                },
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("output_language", resp.json()["detail"])

    def test_upload_valid_audio_returns_job_and_respects_method(self):
        with patch("backend.api._process_meeting_job"):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/upload",
                    files={"file": ("sample.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
                    data={
                        "whisper_model": "small",
                        "language": "hi",
                        "num_speakers": "1",
                        "summarization_method": "extractive",
                    },
                )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["summarization_method"], "extractive")
        self.assertIn("job_id", body)

    def test_method_routing_and_textrank_short_filler_guard(self):
        from src.nlp.summarizer import resolve_method_for_language
        from src.nlp.textrank import SHORT_EXTRACTIVE_MSG, TextRankSummarizer

        # Extractive and mT5 must NOT be switched silently for Hindi
        self.assertEqual(resolve_method_for_language("extractive", "hi"), ("extractive", None))
        self.assertEqual(resolve_method_for_language("mt5", "hi"), ("mt5", None))
        used, note = resolve_method_for_language("bart", "hi")
        self.assertEqual(used, "llm")
        self.assertIn("English-only", note or "")

        # Filler-only and very short (<4 sentences) return a concise note instead of copying text
        short_mixed = (
            "Speaker 1: um\n"
            "Speaker 2: ठीक है।\n"
            "Speaker 1: आज केवल संक्षिप्त परिचय और स्वागत हुआ।\n"
            "Speaker 2: हाँ।\n"
        )
        tr = TextRankSummarizer()
        res = tr.summarize(short_mixed)
        self.assertEqual(res["selected_sentences"], [])
        self.assertEqual(res["summary"], SHORT_EXTRACTIVE_MSG)

    def test_requested_vs_used_persistence_and_export_footer(self):
        from docx import Document

        html_doc = MeetingReportGenerator._build_mom_html(
            title="Hindi Strategy Sync",
            created_at="2026-12-14T00:00:00Z",
            duration_sec=120.0,
            language="hi",
            participants=[],
            executive_summary="यहाँ बैठक का संक्षिप्त सारांश दिया गया है।",
            decisions=[],
            action_items=[],
            discussion_topics=[],
            open_questions=[],
            segments=[],
            technical_line="",
            footer_note="Requested: BART (Local Abstractive), used: LLM (Groq)",
        )
        self.assertIn("Requested: BART (Local Abstractive), used: LLM (Groq)", html_doc)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            temp_db = Path(tmpdir) / "routing.db"
            docx_out = Path(tmpdir) / "routing.docx"
            orig_db_path = backend_db.DB_PATH
            try:
                backend_db.DB_PATH = temp_db
                backend_db.init_db()
                backend_db.save_meeting(
                    {
                        "id": "route1",
                        "title": "Hindi Audio",
                        "filename": "hindi.mp3",
                        "created_at": "2026-12-14T00:00:00Z",
                        "duration": 120.0,
                        "language": "hi",
                        "summarization_method": "llm",
                        "requested_method": "bart",
                        "used_method": "llm",
                        "summarizer_engine": "groq",
                        "speaker_count": 1,
                        "word_count": 50,
                        "segment_count": 2,
                        "summary": {"overview": "सारांश।", "key_points": [], "decisions": []},
                        "action_items": [],
                        "segments": [],
                        "speaker_talk_time": [],
                        "raw_transcript": "पाठ",
                    }
                )
                detail = backend_db.get_meeting("route1")
                self.assertEqual(detail["requested_method"], "bart")
                self.assertEqual(detail["used_method"], "llm")
                listed = backend_db.list_meetings()[0]
                self.assertEqual(listed["requested_method"], "bart")
                self.assertEqual(listed["used_method"], "llm")

                MeetingReportGenerator.generate_docx(
                    output_path=str(docx_out),
                    title="Hindi Audio",
                    executive_summary="सारांश।",
                    action_items=[],
                    language="hi",
                    technical_details={
                        "requested_method": "BART (Local Abstractive)",
                        "used_method": "LLM (Groq)",
                    },
                )
                doc = Document(str(docx_out))
                footer_txt = "".join(p.text for p in doc.sections[0].footer.paragraphs)
                self.assertIn("Requested: BART (Local Abstractive), used: LLM (Groq)", footer_txt)
            finally:
                backend_db.DB_PATH = orig_db_path

    def test_comparison_includes_mt5_and_skips_bart_for_hindi(self):
        fake_primary = {
            "method": "llm",
            "used_method": "llm",
            "engine": "groq",
            "overview": "हिंदी सारांश यहाँ है।",
            "key_points": ["मुख्य बिंदु"],
            "decisions": [],
            "action_items": [],
            "decisions_available": True,
            "action_items_available": True,
            "processing_time_sec": 1.2,
        }

        def _fake_sum(text, method="llm", **kwargs):
            return {
                "method": method,
                "used_method": method,
                "engine": f"fake_{method}",
                "overview": f"Output from {method} यहाँ।",
                "key_points": [],
                "decisions": [],
                "action_items": [],
                "decisions_available": False,
                "action_items_available": False,
                "processing_time_sec": 0.5,
            }

        with patch("backend.api.summarize", side_effect=_fake_sum):
            comp = _run_all_methods_comparison(
                "Speaker 1: आज बैठक हुई।",
                fake_primary,
                transcript_word_count=20,
                language="hi",
            )
        self.assertIn("mt5", comp)
        self.assertIn("extractive", comp)
        self.assertTrue(comp["bart"].get("skipped"))
        self.assertIn("English-only", comp["bart"].get("note", ""))

    def test_loop_collapse_quality_score_and_honest_low_quality_summary(self):
        from src.asr.transcriber import collapse_repetition_loops, compute_transcript_quality
        from src.nlp.summarizer import NEUTRAL_LOW_QUALITY_TITLE

        collapsed, loops = collapse_repetition_loops("अदा अदा अदा अदा अदा आज काम काम काम काम")
        self.assertEqual(collapsed, "अदा अदा आज काम काम")
        self.assertGreaterEqual(loops, 2)

        phrase_collapsed, p_loops = collapse_repetition_loops("कुछ कर जाएं कुछ कर जाएं कुछ कर जाएं कुछ कर जाएं")
        self.assertEqual(phrase_collapsed, "कुछ कर जाएं कुछ कर जाएं")
        self.assertEqual(p_loops, 1)

        poor_segs = [
            {"text": "[unclear]", "start": 0.0, "end": 5.0},
            {"text": "[unclear]", "start": 5.0, "end": 10.0},
            {"text": "अदा अदा और यही सपना दोहराया", "start": 10.0, "end": 15.0},
        ]
        q_level, q_metrics = compute_transcript_quality(
            poor_segs, avg_logprobs=[-1.2, -1.1, -0.9], no_speech_probs=[0.7, 0.65, 0.2]
        )
        self.assertEqual(q_level, "Poor")
        self.assertGreater(q_metrics["unclear_share"], 0.5)

        good_segs = [
            {"text": "We agreed to ship the authentication update on Friday.", "start": 0.0, "end": 8.0},
            {"text": "Sarah will coordinate QA signoff before deployment.", "start": 8.0, "end": 16.0},
        ]
        g_level, _ = compute_transcript_quality(
            good_segs, avg_logprobs=[-0.22, -0.18], no_speech_probs=[0.04, 0.03]
        )
        self.assertEqual(g_level, "Good")

        captured = []

        class HonestGroqClient:
            def __init__(self):
                class Completions:
                    def create(self, **kwargs):
                        captured.append(kwargs["messages"][-1]["content"])

                        class Msg:
                            content = '{"title": "Hallucinated Meeting", "overview": "This appears to be song lyrics rather than a meeting.", "key_points": ["Fake point"], "decisions": ["Fake decision"], "action_items": [{"task": "Fake task"}]}'

                        class Choice:
                            message = Msg()

                        class Resp:
                            choices = [Choice()]

                        return Resp()

                self.chat = type("Chat", (), {"completions": Completions()})()

        with patch.dict(os.environ, {"GROQ_API_KEY": "fake-key"}, clear=False):
            with patch("groq.Groq", return_value=HonestGroqClient()):
                res = summarize(
                    "Speaker 1: अदा अदा [unclear]",
                    method="llm",
                    language="hi",
                    quality_level="Poor",
                    quality_metrics=q_metrics,
                )
        self.assertIn("music or lyrics", captured[0])
        self.assertEqual(res["title"], NEUTRAL_LOW_QUALITY_TITLE)
        self.assertEqual(res["key_points"], [])
        self.assertEqual(res["decisions"], [])
        self.assertEqual(res["action_items"], [])

    def test_topic_timeline_local_timezone_and_appendix_paragraphs(self):
        from src.export.report_generator import (
            _format_datetime_human,
            _prepare_compact_transcript_paragraphs,
            _prepare_discussion_topics,
        )

        # Same-segment topics merge cleanly & real mm:ss timestamps stay consistent
        segs = [
            {"start": 18.0, "end": 30.0, "start_str": "00:18", "speaker": "Speaker 1", "text": "Quarterly budget allocation for mobile launch."},
            {"start": 75.0, "end": 95.0, "start_str": "01:15", "speaker": "Speaker 1", "text": "Security audit compliance milestone deadline Friday."},
        ]
        topics = _prepare_discussion_topics(
            [
                "Budget allocation for launch",
                "Mobile launch quarterly funding",
                "Security audit deadline milestone",
            ],
            executive_summary="We reviewed quarterly progress.",
            segments=segs,
        )
        self.assertEqual(len(topics), 2)
        self.assertEqual(topics[0]["start_time"], "00:18")
        self.assertEqual(topics[1]["start_time"], "01:15")
        self.assertIn(";", topics[0]["summary"])

        # Unreliable topic timestamps omitted consistently across ALL topics
        unmatched = _prepare_discussion_topics(
            ["Budget allocation", "Unrelated completely absent subject matter"],
            executive_summary="",
            segments=segs,
        )
        self.assertTrue(all(t["start_time"] == "" for t in unmatched))

        # Local timezone label rather than UTC
        tz_str = _format_datetime_human("2026-12-14T06:00:00+00:00", tz_offset_minutes=-330, tz_label="IST")
        self.assertIn("IST", tz_str)
        self.assertNotIn("UTC", tz_str)
        self.assertIn("11:30 AM", tz_str)

        # Appendix starts new paragraph after ~35s even when same speaker continues
        long_segs = [
            {"start": 0.0, "end": 12.0, "speaker": "Speaker 1", "text": "First block starts now."},
            {"start": 15.0, "end": 28.0, "speaker": "Speaker 1", "text": "Continues under thirty five seconds."},
            {"start": 38.0, "end": 52.0, "speaker": "Speaker 1", "text": "Starts a fresh time paragraph."},
        ]
        paras = _prepare_compact_transcript_paragraphs(long_segs, skip_fillers=True)
        self.assertEqual(len(paras), 2)
        self.assertEqual(paras[0]["start_str"], "00:00")
        self.assertEqual(paras[1]["start_str"], "00:38")

        # HTML quality warning banner renders cleanly
        html_doc = MeetingReportGenerator._build_mom_html(
            title="Audio transcript (low quality)",
            created_at="2026-12-14T06:00:00Z",
            duration_sec=120.0,
            language="hi",
            participants=[],
            executive_summary="Low quality audio detected.",
            decisions=[],
            action_items=[],
            discussion_topics=[],
            open_questions=[],
            segments=[],
            technical_line="",
            quality_warning="Transcript quality is low. Results may be inaccurate.",
            tz_offset_minutes=-330,
            tz_label="IST",
        )
        self.assertIn("Transcript Quality Notice:", html_doc)
        self.assertIn("IST", html_doc)


class TestJobCancellation(unittest.TestCase):
    """Tests for cooperative Stop/Cancel across pipeline stages and API endpoints."""

    def _poll_until_terminal(self, client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
        import time as _time

        deadline = _time.monotonic() + timeout
        last = {}
        while _time.monotonic() < deadline:
            r = client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            last = r.json()
            if last.get("status") in {"done", "failed", "cancelled"}:
                return last
            _time.sleep(0.05)
        self.fail(f"Job {job_id} did not reach terminal status in {timeout}s; last={last}")

    def _assert_clean_after_cancel(self, client: TestClient, temp_dir: Path, job_id: str) -> None:
        leftovers = list(temp_dir.glob(f"{job_id}*"))
        self.assertEqual(leftovers, [], f"Leftover temp files for {job_id}: {leftovers}")
        meetings = client.get("/api/meetings").json().get("meetings", [])
        self.assertEqual(meetings, [], f"Cancelled job {job_id} leaked into meetings history!")
        rag_status = client.get("/api/rag/status").json()
        self.assertEqual(rag_status.get("indexed_meetings_count", 0), 0)

    def test_cancel_unknown_and_finished_job(self):
        with TestClient(app) as client:
            unk = client.post("/api/jobs/nonexistent_xyz/cancel")
            self.assertEqual(unk.status_code, 200)
            self.assertFalse(unk.json()["cancelled"])
            self.assertEqual(unk.json()["status"], "unknown")
            self.assertTrue(len(unk.json()["message"]) > 5)

        from backend import api as api_mod

        with api_mod._JOBS_LOCK:
            api_mod.JOBS["done_test_job"] = {
                "job_id": "done_test_job",
                "status": "done",
                "progress": 100,
                "stage_label": "Processing complete",
            }
        try:
            with TestClient(app) as client:
                fin = client.post("/api/jobs/done_test_job/cancel")
                self.assertEqual(fin.status_code, 200)
                self.assertFalse(fin.json()["cancelled"])
                self.assertEqual(fin.json()["status"], "done")
                self.assertIn("already done", fin.json()["message"])
        finally:
            with api_mod._JOBS_LOCK:
                api_mod.JOBS.pop("done_test_job", None)

    def test_cancel_during_groq_retry_wait_aborts_promptly(self):
        import threading
        import time as _time
        from src.cancellation import CancelledError, register_job, request_cancel, unregister_job

        fake_client = FakeGroqClient(fail_times=5)
        job_id = "cancel_retry_unit"
        register_job(job_id)

        def _trigger():
            _time.sleep(0.08)
            request_cancel(job_id)

        t = threading.Thread(target=_trigger, daemon=True)
        t.start()
        t0 = _time.perf_counter()
        try:
            with patch.dict(os.environ, {"GROQ_API_KEY": "fake-key"}, clear=False):
                with patch("groq.Groq", return_value=fake_client):
                    with self.assertRaises(CancelledError):
                        _summarize_with_groq(
                            "Speaker 1: Let us review the release checklist for Friday.",
                            groq_api_key="fake-key",
                            job_id=job_id,
                        )
            elapsed = _time.perf_counter() - t0
            self.assertLess(elapsed, 1.5, f"Retry wait was not interruptible (took {elapsed:.2f}s)")
        finally:
            unregister_job(job_id)
            t.join(timeout=1.0)

    def test_cancel_during_transcription_diarization_summarization_and_rerun_followup(self):
        import threading
        import time as _time
        from backend import api as api_mod
        from src.cancellation import CancelledError
        from src.rag import store as rag_store

        orig_db_path = backend_db.DB_PATH
        orig_chroma_dir = rag_store.CHROMA_DIR
        orig_temp_dir = api_mod.TEMP_DIR
        orig_audio_dir = api_mod.AUDIO_DIR

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp_path = Path(tmpdir)
            test_db = tmp_path / "meetings.db"
            test_chroma = tmp_path / "chroma"
            test_temp = tmp_path / "temp"
            test_audio = tmp_path / "audio"
            test_temp.mkdir(parents=True, exist_ok=True)
            test_audio.mkdir(parents=True, exist_ok=True)

            backend_db.DB_PATH = test_db
            rag_store.CHROMA_DIR = test_chroma
            api_mod.TEMP_DIR = test_temp
            api_mod.AUDIO_DIR = test_audio
            backend_db.init_db()

            try:
                def _run_concurrent_upload_and_cancel(entered_evt: threading.Event, form_data: dict, filename: str) -> tuple:
                    resp_box = []
                    with api_mod._JOBS_LOCK:
                        before_ids = set(api_mod.JOBS.keys())

                    def _do_up():
                        resp_box.append(
                            client.post(
                                "/api/upload",
                                files={"file": (filename, b"RIFF0000WAVEfmt ", "audio/wav")},
                                data=form_data,
                            )
                        )

                    up_th = threading.Thread(target=_do_up, daemon=True)
                    up_th.start()
                    self.assertTrue(entered_evt.wait(timeout=5.0), f"{filename} did not enter target stage")
                    with api_mod._JOBS_LOCK:
                        active_ids = [
                            k
                            for k, v in api_mod.JOBS.items()
                            if k not in before_ids and v.get("status") not in {"done", "failed", "cancelled"}
                        ]
                    self.assertEqual(len(active_ids), 1, f"Expected 1 new active job, found {active_ids}")
                    jid = active_ids[0]
                    c_resp = client.post(f"/api/jobs/{jid}/cancel")
                    up_th.join(timeout=10.0)
                    self.assertFalse(up_th.is_alive())
                    self.assertEqual(resp_box[0].status_code, 200)
                    self.assertEqual(resp_box[0].json()["job_id"], jid)
                    return jid, c_resp

                with (
                    patch.object(api_mod.WhisperTranscriber, "_load_model", lambda self: setattr(self, "model", None)),
                    TestClient(app) as client,
                ):
                    # 1) Cancel DURING TRANSCRIPTION
                    asr_entered = threading.Event()

                    def slow_asr(self, audio_path, language=None, progress_callback=None, cancel_check=None):
                        asr_entered.set()
                        for _ in range(100):
                            if progress_callback:
                                progress_callback(0.2, 0.5, 1, 5.0, 25.0)
                            if cancel_check:
                                cancel_check()
                            _time.sleep(0.03)
                        return {
                            "segments": [{"start": 0.0, "end": 2.0, "text": "Done.", "avg_logprob": -0.2, "no_speech_prob": 0.05}],
                            "text": "Done.",
                            "duration": 2.0,
                            "language": "en",
                            "language_confidence": 0.99,
                            "detection_mode": "manual",
                            "quality_level": "Good",
                            "quality_metrics": {},
                        }

                    with patch.object(api_mod.WhisperTranscriber, "transcribe_file", slow_asr):
                        jid, c_resp = _run_concurrent_upload_and_cancel(
                            asr_entered,
                            {"whisper_model": "tiny", "num_speakers": "1", "language": "en", "summarization_method": "extractive"},
                            "cancel_asr.wav",
                        )
                        self.assertEqual(c_resp.status_code, 200)
                        self.assertEqual(c_resp.json()["status"], "cancelling")
                        final_state = self._poll_until_terminal(client, jid)
                        self.assertEqual(final_state["status"], "cancelled")
                        self.assertTrue(final_state.get("message"))
                        self._assert_clean_after_cancel(client, test_temp, jid)

                    # 2) Cancel DURING DIARIZATION (via pyannote hook inside extract_speaker_turns)
                    diar_entered = threading.Event()

                    def fast_asr(self, audio_path, language=None, progress_callback=None, cancel_check=None):
                        if cancel_check:
                            cancel_check()
                        return {
                            "segments": [{"start": 0.0, "end": 4.0, "text": "Hello team, let us verify the quarterly roadmap today.", "avg_logprob": -0.2, "no_speech_prob": 0.05}],
                            "text": "Hello team, let us verify the quarterly roadmap today.",
                            "duration": 4.0,
                            "language": "en",
                            "language_confidence": 0.99,
                            "detection_mode": "manual",
                            "quality_level": "Good",
                            "quality_metrics": {},
                        }

                    class BlockingPyannotePipeline:
                        def __call__(self, audio_input, **kwargs):
                            hook = kwargs.get("hook")
                            diar_entered.set()
                            for i in range(100):
                                if hook:
                                    hook("segmentation", None, completed=i, total=100)
                                _time.sleep(0.03)
                            raise AssertionError("Expected cancellation inside pyannote hook")

                    def fake_prep_wav(self, audio_path):
                        wav_p = test_temp / "mock_16k.wav"
                        import wave
                        with wave.open(str(wav_p), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(16000)
                            wf.writeframes(b"\x00\x00" * 1600)
                        return str(wav_p), True

                    with (
                        patch.object(api_mod.WhisperTranscriber, "transcribe_file", fast_asr),
                        patch.object(api_mod.SpeakerDiarizer, "prepare_wav_16k_mono", fake_prep_wav),
                        patch.object(api_mod.SpeakerDiarizer, "_get_pyannote_pipeline", return_value=BlockingPyannotePipeline()),
                    ):
                        jid, c_resp = _run_concurrent_upload_and_cancel(
                            diar_entered,
                            {"whisper_model": "tiny", "num_speakers": "auto", "language": "en", "summarization_method": "extractive"},
                            "cancel_diar.wav",
                        )
                        self.assertEqual(c_resp.status_code, 200)
                        self.assertEqual(c_resp.json()["status"], "cancelling")
                        final_state = self._poll_until_terminal(client, jid)
                        self.assertEqual(final_state["status"], "cancelled")
                        self.assertFalse((test_temp / "mock_16k.wav").exists(), "Temp 16k wav was not deleted")
                        self._assert_clean_after_cancel(client, test_temp, jid)
                        alive_diar = [th for th in threading.enumerate() if th.name.startswith("diarizer") and th.is_alive()]
                        self.assertEqual(alive_diar, [])

                    # 3) Cancel DURING SUMMARIZATION (compare_all=True)
                    second_method_entered = threading.Event()
                    call_methods = []

                    def fake_summarize_compare(transcript, method="llm", **kwargs):
                        cancel_check = kwargs.get("cancel_check")
                        call_methods.append(method)
                        if len(call_methods) >= 2:
                            second_method_entered.set()
                            for _ in range(100):
                                if cancel_check:
                                    cancel_check()
                                _time.sleep(0.03)
                        return {
                            "method": method,
                            "used_method": method,
                            "requested_method": method,
                            "engine": f"mock-{method}",
                            "overview": "Mock summary.",
                            "key_points": ["Point 1"],
                            "decisions": [],
                            "action_items": [],
                            "decisions_available": False,
                            "action_items_available": False,
                            "processing_time_sec": 0.05,
                        }

                    with (
                        patch.object(api_mod.WhisperTranscriber, "transcribe_file", fast_asr),
                        patch.object(api_mod, "summarize", fake_summarize_compare),
                    ):
                        jid, c_resp = _run_concurrent_upload_and_cancel(
                            second_method_entered,
                            {
                                "whisper_model": "tiny",
                                "num_speakers": "1",
                                "language": "en",
                                "summarization_method": "llm",
                                "compare_all": "true",
                            },
                            "cancel_sum.wav",
                        )
                        final_state = self._poll_until_terminal(client, jid)
                        self.assertEqual(final_state["status"], "cancelled")
                        self._assert_clean_after_cancel(client, test_temp, jid)

                    # 4) Cancel during full API Groq 429 retry wait
                    groq_retrying = threading.Event()

                    class RetryWaitClient:
                        class Completions:
                            def create(self, **kwargs):
                                groq_retrying.set()
                                raise FakeRateLimitException("429 rate limit")

                        def __init__(self):
                            self.chat = type("Chat", (), {"completions": self.Completions()})()

                    def real_groq_with_cancel(transcript, method="llm", **kwargs):
                        with patch.dict(os.environ, {"GROQ_API_KEY": "fake-key"}, clear=False):
                            with patch("groq.Groq", return_value=RetryWaitClient()):
                                return summarize(transcript, method="llm", **kwargs)

                    with (
                        patch.object(api_mod.WhisperTranscriber, "transcribe_file", fast_asr),
                        patch.object(api_mod, "summarize", real_groq_with_cancel),
                    ):
                        t_retry0 = _time.perf_counter()
                        jid, c_resp = _run_concurrent_upload_and_cancel(
                            groq_retrying,
                            {"whisper_model": "tiny", "num_speakers": "1", "language": "en", "summarization_method": "llm"},
                            "cancel_429.wav",
                        )
                        final_state = self._poll_until_terminal(client, jid, timeout=3.0)
                        self.assertEqual(final_state["status"], "cancelled")
                        self.assertLess(_time.perf_counter() - t_retry0, 2.5)
                        self._assert_clean_after_cancel(client, test_temp, jid)

                    # 5) Immediate next job starts and completes cleanly after cancellations
                    with (
                        patch.object(api_mod.WhisperTranscriber, "transcribe_file", fast_asr),
                        patch.object(
                            api_mod,
                            "summarize",
                            lambda transcript, **kwargs: {
                                "method": "extractive",
                                "used_method": "extractive",
                                "requested_method": "extractive",
                                "engine": "textrank",
                                "title": "Recovery Meeting",
                                "overview": "Completed successfully after cancel.",
                                "key_points": [],
                                "decisions": [],
                                "action_items": [],
                                "decisions_available": False,
                                "action_items_available": False,
                                "processing_time_sec": 0.02,
                            },
                        ),
                    ):
                        up2 = client.post(
                            "/api/upload",
                            files={"file": ("after_cancel.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
                            data={"whisper_model": "tiny", "num_speakers": "1", "language": "en", "summarization_method": "extractive"},
                        )
                        self.assertEqual(up2.status_code, 200)
                        done_state = self._poll_until_terminal(client, up2.json()["job_id"])
                        self.assertEqual(done_state["status"], "done")
                        self.assertIsNotNone(done_state.get("meeting_id"))
                        meetings = client.get("/api/meetings").json().get("meetings", [])
                        self.assertEqual(len(meetings), 1)
                        self.assertEqual(meetings[0]["title"], "Recovery Meeting")
            finally:
                backend_db.DB_PATH = orig_db_path
                rag_store.CHROMA_DIR = orig_chroma_dir
                api_mod.TEMP_DIR = orig_temp_dir
                api_mod.AUDIO_DIR = orig_audio_dir
                rag_store._CHROMA_CLIENTS.pop(str(test_chroma.resolve()), None)


if __name__ == "__main__":
    unittest.main()
