"""
Keywords & Topic Modeling Module.
Extracts salient keywords and n-gram phrases using TF-IDF scoring and statistical occurrence.
"""
from typing import List, Dict, Any
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords


class KeywordExtractor:
    """Extracts top keywords and key phrases from meeting transcripts."""

    def __init__(self, top_n: int = 15):
        self.top_n = top_n
        try:
            self.stop_words = set(stopwords.words("english"))
        except Exception:
            self.stop_words = set()

        # Add meeting specific stop words
        self.meeting_stop_words = {
            "think", "know", "going", "like", "yeah", "yes", "okay", "good", "morning",
            "afternoon", "everyone", "meeting", "let", "us", "sure", "thanks", "thank",
            "would", "could", "also", "well", "one", "two", "see", "make", "get"
        }
        self.all_stops = list(self.stop_words.union(self.meeting_stop_words))

    def extract_keywords(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract top keywords using TF-IDF ranking.
        Returns list of dicts: [{"keyword": "inference latency", "score": 0.35}, ...]
        """
        # Clean text
        clean_text = re.sub(r"^[A-Z][a-zA-Z\s]+:", "", text, flags=re.MULTILINE)
        clean_text = re.sub(r"[^a-zA-Z\s]", " ", clean_text).lower()

        if len(clean_text.split()) < 5:
            return []

        # Extract both unigrams and bigrams
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words=self.all_stops,
            max_features=self.top_n * 2,
            token_pattern=r"(?u)\b[a-zA-Z]{3,}\b"
        )

        try:
            tfidf_matrix = vectorizer.fit_transform([clean_text])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]

            keyword_scores = [
                {"keyword": feature_names[i], "score": round(float(scores[i]), 4)}
                for i in range(len(feature_names))
            ]
            # Sort descending
            sorted_keywords = sorted(keyword_scores, key=lambda x: x["score"], reverse=True)
            return sorted_keywords[:self.top_n]
        except Exception as e:
            print(f"[Keywords] Error in TF-IDF extraction: {e}")
            # Fallback simple word counter
            words = [w for w in clean_text.split() if w not in self.all_stops and len(w) > 3]
            counts = Counter(words).most_common(self.top_n)
            return [{"keyword": k, "score": float(v)} for k, v in counts]
