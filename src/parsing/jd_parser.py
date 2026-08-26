"""
Job Description Parser
-----------------------
Splits a JD into required vs. preferred skill sections and pulls out an
experience-year requirement if stated. Like the resume parser, this uses
transparent heuristics rather than a black-box model, which matters for
the "explainable" part of the project.
"""
import re
from dataclasses import dataclass, field

REQUIRED_HEADERS = ["requirements", "must have", "required skills", "required qualifications"]
PREFERRED_HEADERS = ["preferred", "nice to have", "good to have", "bonus", "preferred qualifications"]

EXPERIENCE_RE = re.compile(r"(\d+)\+?\s*(?:-\s*\d+\s*)?years?", re.IGNORECASE)
EDUCATION_KEYWORDS = ["bachelor", "master", "b.tech", "m.tech", "phd", "degree", "b.e", "m.e"]


@dataclass
class ParsedJD:
    raw_text: str
    required_text: str = ""
    preferred_text: str = ""
    min_experience_years: int | None = None
    education_requirement: str = ""


def _split_by_headers(text: str, headers: list[str]) -> str:
    lower = text.lower()
    for h in headers:
        idx = lower.find(h)
        if idx != -1:
            # take from header to next blank-line-delimited section break,
            # capped at ~800 chars so we don't swallow the whole JD
            return text[idx: idx + 800]
    return ""


def parse_job_description(text: str) -> ParsedJD:
    required = _split_by_headers(text, REQUIRED_HEADERS)
    preferred = _split_by_headers(text, PREFERRED_HEADERS)

    # Fallback: if no explicit "Required" section, treat the whole JD as
    # the required-skills pool. Better to over-include than silently
    # produce an empty match.
    if not required:
        required = text

    exp_match = EXPERIENCE_RE.search(text)
    min_years = int(exp_match.group(1)) if exp_match else None

    education = ""
    lower = text.lower()
    for kw in EDUCATION_KEYWORDS:
        if kw in lower:
            education = kw
            break

    return ParsedJD(
        raw_text=text,
        required_text=required,
        preferred_text=preferred,
        min_experience_years=min_years,
        education_requirement=education,
    )
