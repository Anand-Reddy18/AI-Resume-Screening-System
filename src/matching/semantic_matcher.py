"""
Mode 2: Semantic AI matching — Sentence-BERT embeddings + cosine similarity.

Uses a pretrained sentence-transformer to embed resume and JD text into
the same vector space, so conceptually related but lexically different
phrases (e.g. "scikit-learn" vs. "machine learning") score as similar.

Model choice: 'all-MiniLM-L6-v2' — small, fast on CPU, and good enough
quality for this use case. Swap to 'all-mpnet-base-v2' if you want higher
quality and can afford the extra latency/memory.
"""
from functools import lru_cache

from sentence_transformers import SentenceTransformer, util


@lru_cache(maxsize=1)
def _get_model():
    # Cached so the (relatively slow) model load only happens once per
    # process, not once per comparison.
    return SentenceTransformer("all-MiniLM-L6-v2")


def semantic_similarity(resume_text: str, jd_text: str) -> float:
    model = _get_model()
    embeddings = model.encode([resume_text, jd_text], convert_to_tensor=True)
    score = util.cos_sim(embeddings[0], embeddings[1]).item()
    # cosine sim for sentence embeddings is typically in [-1, 1] but in
    # practice clusters in [0, 1] for related professional text; clip for
    # a clean percentage display.
    return max(0.0, min(1.0, score))


def semantic_rank(resume_texts: dict[str, str], jd_text: str) -> list[tuple[str, float]]:
    model = _get_model()
    jd_embedding = model.encode(jd_text, convert_to_tensor=True)

    ids = list(resume_texts.keys())
    resume_embeddings = model.encode([resume_texts[i] for i in ids], convert_to_tensor=True)

    scores = util.cos_sim(resume_embeddings, jd_embedding).squeeze(-1).tolist()
    scored = list(zip(ids, [max(0.0, min(1.0, s)) for s in scores]))
    return sorted(scored, key=lambda x: x[1], reverse=True)
