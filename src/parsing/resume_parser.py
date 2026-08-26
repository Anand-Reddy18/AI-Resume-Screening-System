"""Resume parser for PDF/DOCX files.

Extracts text plus lightweight, explainable candidate metadata. Resume formats
are inconsistent, so this module intentionally uses deterministic heuristics.
"""
import re
from pathlib import Path
from dataclasses import dataclass, field

import pdfplumber
import docx

SECTION_HEADERS = {
    "education": ["education", "academic background", "academic qualifications", "qualification", "qualifications"],
    "experience": ["experience", "work experience", "employment history", "professional experience", "internship", "internships"],
    "projects": ["projects", "academic projects", "personal projects", "project experience"],
    "skills": ["skills", "technical skills", "core competencies", "key skills", "technologies"],
    "certifications": ["certifications", "certificates", "licenses"],
    "summary": ["summary", "professional summary", "profile", "objective", "career objective"],
}

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3,5}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}")
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9._-]+", re.I)
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9._-]+", re.I)
EXPERIENCE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\+?\s+years?\b", re.I)


@dataclass
class ParsedResume:
    filename: str
    raw_text: str
    name: str = ""
    email: str = ""
    phone: str = ""
    linkedin: str = ""
    github: str = ""
    sections: dict = field(default_factory=dict)
    stated_experience_years: float | None = None


def _extract_text_pdf(path: str) -> str:
    chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            chunks.append(page.extract_text() or "")
    return "\n".join(chunks)


def _extract_text_docx(path: str) -> str:
    document = docx.Document(path)
    return "\n".join(p.text for p in document.paragraphs)


def _guess_name(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if EMAIL_RE.search(line) or "http" in line.lower() or PHONE_RE.fullmatch(line):
            continue
        if 1 < len(line.split()) <= 5 and not any(ch.isdigit() for ch in line):
            return line
        break
    return ""


def _split_sections(text: str) -> dict:
    sections = {}
    current = "header"
    buffer = []

    def flush():
        value = "\n".join(buffer).strip()
        if value:
            sections[current] = (sections.get(current, "") + "\n" + value).strip()

    normalized = {
        alias.strip().lower().rstrip(":"): key
        for key, aliases in SECTION_HEADERS.items()
        for alias in aliases
    }
    for line in text.splitlines():
        stripped = line.strip().lower().rstrip(":")
        matched = normalized.get(stripped)
        if matched:
            flush()
            buffer = []
            current = matched
        else:
            buffer.append(line)
    flush()
    return sections


def parse_resume(path: str) -> ParsedResume:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        text = _extract_text_pdf(path)
    elif ext == ".docx":
        text = _extract_text_docx(path)
    else:
        raise ValueError(f"Unsupported resume format: {ext}. Use PDF or DOCX.")

    email = EMAIL_RE.search(text)
    phone = PHONE_RE.search(text)
    linkedin = LINKEDIN_RE.search(text)
    github = GITHUB_RE.search(text)
    exp = EXPERIENCE_RE.search(text)

    return ParsedResume(
        filename=Path(path).name,
        raw_text=text,
        name=_guess_name(text),
        email=email.group(0) if email else "",
        phone=phone.group(0) if phone else "",
        linkedin=linkedin.group(0) if linkedin else "",
        github=github.group(0) if github else "",
        sections=_split_sections(text),
        stated_experience_years=float(exp.group(1)) if exp else None,
    )


def parse_resumes_in_folder(folder: str) -> list[ParsedResume]:
    """Batch-parse all PDF/DOCX resumes in a folder."""
    results = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in (".pdf", ".docx"):
            results.append(parse_resume(str(path)))
    return results
