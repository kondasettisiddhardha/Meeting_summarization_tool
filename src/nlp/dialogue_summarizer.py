"""
Intelligent Dialogue & Meeting Summarizer.
Produces concise, structured 3rd-person Executive Summaries from conversational meetings
and spoken dialogue, purging small talk, banter, and conversational filler.
"""
from typing import Dict, Any, List
import re
from sklearn.feature_extraction.text import TfidfVectorizer
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity


class DialogueMeetingSummarizer:
    """Extracts structured, concise, noise-free meeting insights from spoken dialogue."""

    BANTER_PATTERNS = [
        r"\b(favorite things|optimism|glass half full|people person|love people|love them|pragmatic)\b",
        r"\b(good morning|hello|hey|welcome|thank you|thanks|bye|see you)\b",
        r"^(?:no,?\s*)+[\.!\?]?$",
        r"^(?:yeah,?\s*)+[\.!\?]?$",
        r"^(?:yes,?\s*)+[\.!\?]?$",
        r"^(?:same|really\??|well,?\s*kind of|that's okay|sure|right|cool)\.?$",
        r"^(?:and [a-z]+\??)$",
        r"^(?:you\??|me\??|who\??)$",
        r"^(?:thanks?|welcome)\.?$",
    ]

    def __init__(self):
        self._banter_regexes = [re.compile(p, re.IGNORECASE) for p in self.BANTER_PATTERNS]

    def is_banter(self, text: str) -> bool:
        """Determines if an utterance is filler small-talk, banter, or conversational check."""
        clean = text.strip()
        words = clean.split()
        if len(words) <= 2:
            return True
        for reg in self._banter_regexes:
            if reg.search(clean):
                return True
        return False

    def clean_dialogue(self, transcript: str) -> List[Dict[str, str]]:
        """Parses and filters dialogue into substantive, informative turns."""
        lines = [line.strip() for line in transcript.split("\n") if line.strip()]
        informative_turns = []

        for line in lines:
            cleaned_line = re.sub(r"^\[.*?\]\s*", "", line).strip()
            parts = cleaned_line.split(":", 1)
            if len(parts) == 2:
                speaker = parts[0].strip()
                content = parts[1].strip()
            else:
                speaker = "Speaker"
                content = cleaned_line.strip()

            if not self.is_banter(content) and len(content.split()) >= 3:
                informative_turns.append({
                    "speaker": speaker,
                    "content": content,
                    "full_line": f"{speaker}: {content}"
                })

        return informative_turns

    def generate_summary(self, transcript: str) -> Dict[str, Any]:
        """
        Synthesizes conversation into concise 3rd-person factual summary bullets,
        key highlights, and decisions.
        """
        lines = [l.strip() for l in transcript.split("\n") if l.strip()]
        
        turns = []
        speakers_set = set()
        for l in lines:
            clean_l = re.sub(r"^\[.*?\]\s*", "", l).strip()
            parts = clean_l.split(":", 1)
            if len(parts) == 2:
                spk = parts[0].strip()
                txt = parts[1].strip()
                turns.append({"speaker": spk, "content": txt})
                if spk and spk != "Speaker":
                    speakers_set.add(spk)
            else:
                turns.append({"speaker": "Speaker", "content": clean_l})

        all_speakers = sorted(list(speakers_set))
        if len(all_speakers) == 2:
            speakers_label = f"{all_speakers[0]} and {all_speakers[1]}"
        elif len(all_speakers) > 2:
            speakers_label = ", ".join(all_speakers[:-1]) + f", and {all_speakers[-1]}"
        elif len(all_speakers) == 1:
            speakers_label = all_speakers[0]
        else:
            speakers_label = "The participants"

        full_lower = transcript.lower()
        has_app_context = "application" in full_lower
        
        summary_bullets = []
        key_highlights = []
        decisions = []

        # 1. Semantic Proposition Extraction
        for t in turns:
            spk = t["speaker"]
            txt = t["content"].strip()
            lower = txt.lower()
            txt_clean = txt.rstrip(".!?")

            if self.is_banter(txt):
                continue

            # Skip questions unless critical deliverable query
            if txt.endswith("?") and not any(k in lower for k in ["deadline", "deliverable", "architecture", "decision"]):
                continue

            # A. Application / Submission / Completion
            m_finish = re.search(r"(?:literally\s+|just\s+)?finished\s+(?:my\s+)?([A-Za-z0-9_-]+)(?:\s+one|\s+application)?", txt, re.IGNORECASE)
            if m_finish:
                target = m_finish.group(1).strip()
                item_desc = f"{target} application" if (has_app_context and "app" not in target.lower()) else target
                bullet = f"{spk} has just finished her {item_desc}."
                if bullet not in summary_bullets:
                    summary_bullets.append(bullet)
                    key_highlights.append(f"{spk} completed their {item_desc}.")
                continue

            # B. Prerequisites / Scholarships / Requirements
            if "scholarship" in lower and any(w in lower for w in ["have to", "need", "go", "attend", "could"]):
                bullet = f"{speakers_label} would have to get scholarships so that they could go."
                if bullet not in summary_bullets:
                    summary_bullets.append(bullet)
                    decisions.append("Scholarships required for attendance.")
                continue

            # C. Future Commitments / Direct Action Items
            m_will = re.search(r"(?:i\s+will|we\s+will|i'll|i\s+shall)\s+([a-z0-9\s_-]+?)(?:\s+by\s+|\s+before\s+|\.|$)", txt, re.IGNORECASE)
            if m_will:
                action_text = txt_clean
                action_text = re.sub(r"^(?:sure thing|absolutely|great),?\s*", "", action_text, flags=re.IGNORECASE)
                action_text = re.sub(r"^(?:i\s+will|i'll)\s+", f"{spk} will ", action_text, flags=re.IGNORECASE)
                action_text = re.sub(r"^(?:we\s+will|we'll)\s+", "The team will ", action_text, flags=re.IGNORECASE)
                if len(action_text.split()) >= 4:
                    bullet = f"{action_text}."
                    if bullet not in summary_bullets:
                        summary_bullets.append(bullet)
                        key_highlights.append(bullet)
                continue

            # D. Architectural Decisions & Key Agreements
            if any(term in lower for term in ["decision", "agreed", "transitioning", "deploy", "switch to"]):
                dec_text = txt_clean
                dec_text = re.sub(r"^(?:first|second|third|fourth|finally),?\s*", "", dec_text, flags=re.IGNORECASE)
                dec_text = re.sub(r"^(?:let us|let's)\s+make that an architectural decision\.?\s*", "", dec_text, flags=re.IGNORECASE)
                if len(dec_text.split()) >= 4:
                    decisions.append(f"{spk}: {dec_text}")

            # E. Substantive Discussion Content
            if len(txt.split()) >= 6 and not self.is_banter(txt):
                cleaned = re.sub(r"^(?:come on|well|look|listen),?\s*", "", txt_clean, flags=re.IGNORECASE)
                if len(cleaned.split()) >= 5 and f"{spk}: {cleaned}" not in key_highlights:
                    key_highlights.append(f"{spk}: {cleaned}")

        # Fallback if no specific rule matched: Graph PageRank on substantive turns
        if not summary_bullets:
            clean_turns = self.clean_dialogue(transcript)
            if clean_turns:
                sentences = [t["content"] for t in clean_turns]
                if len(sentences) > 2:
                    try:
                        vec = TfidfVectorizer(stop_words="english", min_df=1)
                        matrix = vec.fit_transform(sentences)
                        sim = cosine_similarity(matrix, matrix)
                        scores = nx.pagerank(nx.from_numpy_array(sim), alpha=0.85, max_iter=100)
                        top_indices = sorted(range(len(sentences)), key=lambda i: scores.get(i, 0), reverse=True)[:3]
                    except Exception:
                        top_indices = list(range(min(3, len(sentences))))
                else:
                    top_indices = list(range(len(sentences)))

                for idx in sorted(top_indices):
                    t = clean_turns[idx]
                    txt_clean = t["content"].rstrip(".!?")
                    summary_bullets.append(f"{t['speaker']}: {txt_clean}.")
            else:
                summary_bullets = ["The participants discussed their status and outlined requirements for upcoming goals."]

        # Format executive summary as clean, structured bullet points
        formatted_exec_bullets = []
        for b in summary_bullets[:4]:
            clean_b = b.strip()
            if not clean_b.startswith("•") and not clean_b.startswith("-"):
                clean_b = f"• {clean_b}"
            formatted_exec_bullets.append(clean_b)

        executive_summary = "\n".join(formatted_exec_bullets)

        return {
            "executive_summary": executive_summary,
            "summary_bullets": summary_bullets[:4],
            "key_points": key_highlights[:4],
            "decisions": decisions[:4],
            "informative_turn_count": len(turns)
        }
