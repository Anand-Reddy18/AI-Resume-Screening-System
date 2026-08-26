"""
Resume Quality Score
---------------------
Scores a resume on its own merits (not against any specific JD) across
five dimensions. This is a heuristic rubric, not a learned model — cheap
to compute and, importantly, easy to explain to a user why they got the
score they did.
"""
from dataclasses import dataclass

REQUIRED_SECTIONS = ["education", "experience", "projects", "skills"]
KEYWORD_POOL = [
    "python", "machine learning", "sql", "data analysis", "deep learning",
    "nlp", "cloud", "git", "communication", "leadership", "teamwork",
]


@dataclass
class QualityScore:
    skills: int
    experience: int
    projects: int
    keywords: int
    completeness: int
    overall: int


def _score_completeness(sections: dict) -> int:
    present = sum(1 for s in REQUIRED_SECTIONS if sections.get(s, "").strip())
    return round((present / len(REQUIRED_SECTIONS)) * 100)


def _score_keyword_density(text: str) -> int:
    text_lower = text.lower()
    hits = sum(1 for kw in KEYWORD_POOL if kw in text_lower)
    return round(min(hits / len(KEYWORD_POOL), 1.0) * 100)


def _score_section_richness(section_text: str, target_word_count: int) -> int:
    word_count = len(section_text.split())
    return round(min(word_count / target_word_count, 1.0) * 100)


def score_resume_quality(sections: dict, resume_skills: set[str]) -> QualityScore:
    skills_score = round(min(len(resume_skills) / 12, 1.0) * 100)  # 12+ distinct skills = full marks
    experience_score = _score_section_richness(sections.get("experience", ""), target_word_count=80)
    projects_score = _score_section_richness(sections.get("projects", ""), target_word_count=60)
    keywords_score = _score_keyword_density(sections.get("header", "") + " ".join(sections.values()))
    completeness_score = _score_completeness(sections)

    overall = round(
        0.25 * skills_score
        + 0.20 * experience_score
        + 0.20 * projects_score
        + 0.15 * keywords_score
        + 0.20 * completeness_score
    )

    return QualityScore(
        skills=skills_score,
        experience=experience_score,
        projects=projects_score,
        keywords=keywords_score,
        completeness=completeness_score,
        overall=overall,
    )
