"""
Mode 1: Traditional NLP baseline — TF-IDF + cosine similarity.

This exists deliberately as a baseline to compare against the semantic
model. It will systematically under-score resumes that describe the same
skill with different words than the JD (e.g. "built predictive models"
vs. "machine learning experience") — that gap is exactly what Mode 2
(semantic_matcher.py) is meant to close, and the difference between the
two scores is a useful, explainable signal in its own right.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """Returns a 0-1 similarity score between resume and JD text."""
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return float(score)


def tfidf_rank(resume_texts: dict[str, str], jd_text: str) -> list[tuple[str, float]]:
    """
    Ranks multiple resumes against one JD.
    resume_texts: {resume_id: text}
    Returns list of (resume_id, score) sorted descending.
    """
    scores = [(rid, tfidf_similarity(text, jd_text)) for rid, text in resume_texts.items()]
    return sorted(scores, key=lambda x: x[1], reverse=True)
