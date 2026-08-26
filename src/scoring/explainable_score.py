"""
Explainable Score
-----------------
Combines TF-IDF, semantic similarity, and skill-match ratio into one
final score, and produces a human-readable explanation (+/- bullet list)
of why a resume scored the way it did — the part that makes the system
defensible in an interview rather than a black box.

Weighting is intentionally simple and exposed as constants so it's easy
to justify / tune: "I weighted semantic similarity highest because it
best captures conceptual relevance beyond keyword overlap."
"""
from dataclasses import dataclass, field

from src.matching.tfidf_matcher import tfidf_similarity
from src.matching.semantic_matcher import semantic_similarity
from src.extraction.skill_extractor import SkillExtractor
from src.scoring.skill_gap import analyze_skill_gap, SkillGapResult

# Weights must sum to 1.0
WEIGHT_TFIDF = 0.25
WEIGHT_SEMANTIC = 0.45
WEIGHT_SKILL = 0.30

EXPERIENCE_PENALTY_PER_YEAR_SHORT = 0.05  # deducted from final score per year short of requirement


@dataclass
class MatchExplanation:
    candidate_name: str
    tfidf_score: float
    semantic_score: float
    skill_match_score: float
    final_score: float
    skill_gap: SkillGapResult
    experience_note: str = ""
    positives: list[str] = field(default_factory=list)
    negatives: list[str] = field(default_factory=list)


def _build_explanation_bullets(skill_gap: SkillGapResult, semantic_score: float,
                                experience_note: str) -> tuple[list[str], list[str]]:
    positives = [f"Relevant skill: {s}" for s in skill_gap.matched[:6]]
    if semantic_score > 0.7:
        positives.append("Strong overall conceptual/contextual match with job description")

    negatives = [f"No {s} experience detected" for s in skill_gap.missing[:6]]
    if experience_note:
        negatives.append(experience_note)

    return positives, negatives


def score_resume_against_jd(resume_text: str, jd_text: str, jd_required_skills_text: str,
                             candidate_name: str = "Candidate",
                             candidate_years_experience: int | None = None,
                             jd_min_years: int | None = None,
                             extractor: SkillExtractor = None) -> MatchExplanation:
    extractor = extractor or SkillExtractor()

    tfidf_score = tfidf_similarity(resume_text, jd_text)
    semantic_score = semantic_similarity(resume_text, jd_text)

    resume_skills = extractor.extract_skill_set(resume_text)
    jd_skills = extractor.extract_skill_set(jd_required_skills_text)
    skill_gap = analyze_skill_gap(resume_skills, jd_skills)

    final_score = (
        WEIGHT_TFIDF * tfidf_score
        + WEIGHT_SEMANTIC * semantic_score
        + WEIGHT_SKILL * skill_gap.match_ratio
    )

    experience_note = ""
    if jd_min_years is not None and candidate_years_experience is not None:
        shortfall = jd_min_years - candidate_years_experience
        if shortfall > 0:
            experience_note = f"Job requests {jd_min_years}+ years experience; candidate has {candidate_years_experience}"
            final_score -= min(shortfall * EXPERIENCE_PENALTY_PER_YEAR_SHORT, 0.3)

    final_score = max(0.0, min(1.0, final_score))

    positives, negatives = _build_explanation_bullets(skill_gap, semantic_score, experience_note)

    return MatchExplanation(
        candidate_name=candidate_name,
        tfidf_score=round(tfidf_score, 3),
        semantic_score=round(semantic_score, 3),
        skill_match_score=round(skill_gap.match_ratio, 3),
        final_score=round(final_score, 3),
        skill_gap=skill_gap,
        experience_note=experience_note,
        positives=positives,
        negatives=negatives,
    )


def rank_candidates(resumes: dict[str, str], jd_text: str, jd_required_skills_text: str,
                     names: dict[str, str] = None) -> list[MatchExplanation]:
    """
    resumes: {resume_id: resume_text}
    names: optional {resume_id: display_name}
    Returns list of MatchExplanation sorted by final_score descending.
    """
    extractor = SkillExtractor()  # build once, reuse across all resumes
    names = names or {}

    results = [
        score_resume_against_jd(
            resume_text=text,
            jd_text=jd_text,
            jd_required_skills_text=jd_required_skills_text,
            candidate_name=names.get(rid, rid),
            extractor=extractor,
        )
        for rid, text in resumes.items()
    ]
    return sorted(results, key=lambda r: r.final_score, reverse=True)
