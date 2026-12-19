"""Askora HelpMate - NLP engine.

Pipeline: clean -> tokenize -> remove stop words -> stem (NLTK)
          -> TF-IDF vectors -> cosine similarity -> best FAQ.
"""
import json
import random
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQ_PATH = Path(__file__).parent / "faqs.json"
MATCH_THRESHOLD = 0.30   # below this, the question counts as "not understood"
HINT_THRESHOLD = 0.12    # below this, we do not even suggest a close FAQ

FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "to", "of", "and",
    "or", "in", "on", "at", "for", "with", "i", "me", "my", "you", "your", "it",
    "this", "that", "can", "do", "does", "did", "how", "what", "will", "would",
    "should", "could", "please", "there", "any", "so", "if", "about",
}


def _load_stopwords():
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
        except Exception:
            words = set(FALLBACK_STOPWORDS)
    # negations change meaning, so keep them
    return words - {"not", "no", "nor"}


class FAQChatbot:
    def __init__(self, faq_path=FAQ_PATH):
        self.stop_words = _load_stopwords()
        self.stemmer = PorterStemmer()
        self.tokenizer = RegexpTokenizer(r"[a-z0-9]+")
        self.faqs = json.loads(Path(faq_path).read_text(encoding="utf-8"))
        self._build_index()

    # ---------- preprocessing ----------
    def preprocess(self, text):
        """Lowercase, tokenize, drop stop words, stem."""
        tokens = self.tokenizer.tokenize(text.lower())
        return " ".join(
            self.stemmer.stem(t) for t in tokens if t not in self.stop_words
        )

    # ---------- index ----------
    def _build_index(self):
        self.texts, self.owner = [], []   # one row per question/variant
        for i, faq in enumerate(self.faqs):
            for phrase in [faq["question"]] + faq.get("variants", []):
                cleaned = self.preprocess(phrase)
                if cleaned:
                    self.texts.append(cleaned)
                    self.owner.append(i)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def _scores_per_faq(self, cleaned_query):
        sims = cosine_similarity(self.vectorizer.transform([cleaned_query]), self.matrix)[0]
        best = [0.0] * len(self.faqs)
        for sim, idx in zip(sims, self.owner):
            best[idx] = max(best[idx], float(sim))
        return best

    # ---------- public API ----------
    def get_response(self, message):
        message = (message or "").strip()
        if not message:
            return self._fallback([], "Please type a question and I'll look for an answer.")

        cleaned = self.preprocess(message)
        if not cleaned:
            return self._fallback([])

        scores = self._scores_per_faq(cleaned)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top = ranked[0]

        if scores[top] >= MATCH_THRESHOLD:
            return {
                "matched": True,
                "answer": self.faqs[top]["answer"],
                "matched_question": self.faqs[top]["question"],
                "confidence": round(scores[top], 2),
                "suggestions": [],
            }

        close = [self.faqs[i]["question"] for i in ranked[:3] if scores[i] >= HINT_THRESHOLD]
        return self._fallback(close)

    def _fallback(self, suggestions, text=None):
        if not suggestions:
            pool = [f["question"] for f in self.faqs[2:]]
            suggestions = random.sample(pool, 3)
        return {
            "matched": False,
            "answer": text or "I'm not sure I understood that one. Try rephrasing it, or pick a question below. You can also email support@askora.example.",
            "matched_question": None,
            "confidence": 0.0,
            "suggestions": suggestions,
        }
