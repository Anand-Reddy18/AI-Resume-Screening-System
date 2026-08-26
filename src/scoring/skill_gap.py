"""
Skill-Gap Analysis
------------------
Compares extracted resume skills against extracted JD skills and produces
matched/missing sets plus a templated (not LLM-generated) improvement
suggestion per missing skill. Keeping this templated rather than calling
an LLM keeps the system fast, deterministic, and cheap to run over many
resumes — worth being upfront about this in any report/demo rather than
calling it "AI-generated."
"""
from dataclasses import dataclass

SUGGESTION_TEMPLATES = {
    "Docker": "Consider adding a project where you containerize an application or ML API using Docker.",
    "AWS": "Consider gaining hands-on AWS experience (e.g. deploying a model on EC2/SageMaker) and adding it as a project.",
    "PyTorch": "Consider implementing a project in PyTorch to demonstrate deep learning framework experience.",
    "Kubernetes": "Consider learning Kubernetes basics and documenting a deployment/orchestration project.",
    "MLOps": "Consider adding a project that covers the full ML lifecycle: training, versioning, deployment, and monitoring.",
}
DEFAULT_SUGGESTION = "The job requires {skill}. Consider adding a project or coursework that demonstrates hands-on experience with it."


@dataclass
class SkillGapResult:
    matched: list[str]
    missing: list[str]
    extra: list[str]  # skills candidate has that JD didn't ask for
    suggestions: list[str]
    match_ratio: float  # matched / total required


def analyze_skill_gap(resume_skills: set[str], jd_skills: set[str]) -> SkillGapResult:
    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    extra = sorted(resume_skills - jd_skills)

    suggestions = [
        SUGGESTION_TEMPLATES.get(skill, DEFAULT_SUGGESTION.format(skill=skill))
        for skill in missing
    ]

    total_required = len(jd_skills) or 1
    match_ratio = len(matched) / total_required

    return SkillGapResult(
        matched=matched,
        missing=missing,
        extra=extra,
        suggestions=suggestions,
        match_ratio=round(match_ratio, 3),
    )
