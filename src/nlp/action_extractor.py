"""
Rule-Based Action Item Extractor.
Extracts tasks, assignees, and deadlines from meeting transcripts without requiring external LLM APIs.
"""
from typing import List, Dict, Any
import re
import nltk
from nltk.tokenize import sent_tokenize


class ActionItemExtractor:
    """Extracts action items, owners, and dates using linguistic heuristics and regex patterns."""

    # Modal and commitment patterns
    COMMITMENT_PATTERNS = [
        r"\b(?:will|shall|agreed to|going to|needs to|must|should|have to)\b\s+([a-z].+)",
        r"\b(?:take responsibility for|handle|take care of|responsible for)\b\s+([a-z].+)",
        r"\b(?:please|can you|could you)\s+([a-z].+)",
        r"\b(?:action item|to-do|todo):\s*(.+)",
        r"\b(?:assigned to)\s+([A-Z][a-z]+)\b",
    ]

    # Deadline patterns
    DEADLINE_PATTERNS = [
        r"\b(?:by|before|until|due on|due by)\s+(?:next\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|[a-z]+\s+\d{1,2}(?:st|nd|rd|th)?|\d{1,2}(?:st|nd|rd|th)?\s+[a-z]+|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|tomorrow|today|end of (?:the\s+)?(?:day|week|month|sprint))\b",
        r"\b(?:by\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b",
        r"\bnext\s+(?:week|month|quarter|monday|tuesday|wednesday|thursday|friday)\b",
    ]

    def __init__(self):
        self._date_regex = re.compile("|".join(self.DEADLINE_PATTERNS), re.IGNORECASE)

    def extract_deadline(self, sentence: str) -> str:
        """Extract explicit deadline mention from sentence."""
        match = self._date_regex.search(sentence)
        if match:
            return match.group(0).strip()
        return "Not specified"

    def extract_speaker_and_text(self, line: str) -> tuple[str, str]:
        """Extract speaker prefix if present (e.g. 'Sarah Chen: I will ...')."""
        match = re.match(r"^([A-Z][a-zA-Z\s]+):\s*(.+)$", line)
        if match:
            return match.group(1).strip(), match.group(2).strip()
        return "Unassigned", line

    def extract_actions(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract all action items from the transcript.
        Returns a list of dictionaries with task, assignee, deadline, and source_sentence.
        """
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        action_items: List[Dict[str, Any]] = []
        seen_tasks = set()

        for line in lines:
            speaker, content = self.extract_speaker_and_text(line)
            sentences = sent_tokenize(content)

            for sentence in sentences:
                clean_sent = sentence.strip()
                if len(clean_sent.split()) < 4:
                    continue

                is_action = False
                matched_task = clean_sent
                assignee = speaker

                # Check for "I will..." or "We will..."
                if re.search(r"\bI\s+(?:will|can|shall|am going to|have taken)\b", clean_sent, re.IGNORECASE):
                    is_action = True
                    assignee = speaker

                # Check for assignment directed to someone else: "Priya, can you prepare..."
                direct_mention = re.match(r"^([A-Z][a-z]+),\s*(?:can you|could you|please|will you)\s+(.+)", clean_sent, re.IGNORECASE)
                if direct_mention:
                    is_action = True
                    assignee = direct_mention.group(1)
                    matched_task = direct_mention.group(2)

                # Check general commitment patterns
                for pattern in self.COMMITMENT_PATTERNS:
                    if re.search(pattern, clean_sent, re.IGNORECASE):
                        is_action = True
                        break

                # Check numbered lists of action items: "1. Ryan to finalize..."
                numbered_match = re.match(r"^\d+[\.\)]\s*([A-Z][a-z]+)?\s*(?:to\s+)?(.+)", clean_sent)
                if numbered_match:
                    is_action = True
                    if numbered_match.group(1):
                        assignee = numbered_match.group(1)
                    matched_task = numbered_match.group(2)

                if is_action:
                    deadline = self.extract_deadline(clean_sent)
                    # Deduplication key
                    key = clean_sent.lower()
                    if key not in seen_tasks:
                        seen_tasks.add(key)
                        action_items.append({
                            "task": matched_task,
                            "assignee": assignee,
                            "deadline": deadline,
                            "priority": "High" if "today" in deadline.lower() or "urgent" in clean_sent.lower() else "Medium",
                            "source_sentence": clean_sent
                        })

        return action_items
