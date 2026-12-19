"""
Sentiment & Tone Analysis for Meetings.
Calculates meeting polarity, sentiment progression over time, and speaker tone.
"""
from typing import List, Dict, Any
import re
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize


class MeetingSentimentAnalyzer:
    """Analyzes sentiment trajectory and emotional tone of meeting dialogues."""

    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Perform comprehensive sentiment analysis on the transcript.
        Returns overall metrics, timeline progression, and speaker sentiment breakdown.
        """
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        
        timeline: List[Dict[str, Any]] = []
        speaker_scores: Dict[str, List[float]] = {}
        
        all_compounds: List[float] = []
        pos_count, neu_count, neg_count = 0, 0, 0
        step_index = 1

        for line in lines:
            # Extract speaker if available
            speaker_match = re.match(r"^([A-Z][a-zA-Z\s]+):\s*(.+)$", line)
            if speaker_match:
                speaker = speaker_match.group(1).strip()
                content = speaker_match.group(2).strip()
            else:
                speaker = "Participant"
                content = line

            sentences = sent_tokenize(content)
            for s in sentences:
                clean_s = s.strip()
                if len(clean_s.split()) < 3:
                    continue

                scores = self.sia.polarity_scores(clean_s)
                compound = scores["compound"]
                all_compounds.append(compound)

                if compound >= 0.05:
                    label = "Positive"
                    pos_count += 1
                elif compound <= -0.05:
                    label = "Negative"
                    neg_count += 1
                else:
                    label = "Neutral"
                    neu_count += 1

                timeline.append({
                    "step": step_index,
                    "speaker": speaker,
                    "compound": round(compound, 3),
                    "sentiment": label,
                    "sentence": clean_s[:80] + ("..." if len(clean_s) > 80 else "")
                })
                step_index += 1

                if speaker != "Participant":
                    speaker_scores.setdefault(speaker, []).append(compound)

        total_sents = len(all_compounds) or 1
        avg_compound = round(sum(all_compounds) / total_sents, 3) if all_compounds else 0.0

        if avg_compound >= 0.1:
            overall_tone = "Positive / Collaborative"
        elif avg_compound <= -0.1:
            overall_tone = "Critical / Challenging"
        else:
            overall_tone = "Objective / Balanced"

        # Calculate speaker averages
        speakers_summary = []
        for spk, scores_list in speaker_scores.items():
            if scores_list:
                spk_avg = sum(scores_list) / len(scores_list)
                speakers_summary.append({
                    "speaker": spk,
                    "utterance_count": len(scores_list),
                    "average_sentiment": round(spk_avg, 3),
                    "tone": "Positive" if spk_avg >= 0.05 else ("Negative" if spk_avg <= -0.05 else "Neutral")
                })

        return {
            "overall_compound": avg_compound,
            "overall_tone": overall_tone,
            "distribution": {
                "positive_pct": round((pos_count / total_sents) * 100, 1),
                "neutral_pct": round((neu_count / total_sents) * 100, 1),
                "negative_pct": round((neg_count / total_sents) * 100, 1),
                "positive_count": pos_count,
                "neutral_count": neu_count,
                "negative_count": neg_count,
            },
            "timeline": timeline,
            "speakers_summary": sorted(speakers_summary, key=lambda x: x["utterance_count"], reverse=True)
        }
