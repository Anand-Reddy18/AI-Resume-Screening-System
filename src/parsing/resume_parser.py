"""
Resume Parser
-------------
Extracts raw text and coarse structured sections (education, experience,
projects, skills) from PDF or DOCX resumes.

Design note: resumes have no standard schema, so this uses a heuristic
section-header approach rather than trying to fully "understand" layout.
It is intentionally simple and transparent so its failures are easy to
debug and explain in a report/demo.
"""
import re
from pathlib import Path
from dataclasses import dataclass, field

import pdfplumber
import docx


SECTION_HEADERS = {
    "education": ["education", "academic background", "qualification"],
    "experience": ["experience", "work experience", "employment history", "internship", "internships"],
    "projects": ["projects", "academic projects", "personal projects"],
    "skills": ["skills", "technical skills", "core competencies", "key skills"],
    "certifications": ["certifications", "certificates", "licenses"],
}

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3,5}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}")


@dataclass
class ParsedResume:
    filename: str
    raw_text: str
    name: str = ""
    email: str = ""
    phone: str = ""
    sections: dict = field(default_factory=dict)


def _extract_text_pdf(path: str) -> str:
    text_chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_chunks.append(page_text)
    return "\n".join(text_chunks)


def _extract_text_docx(path: str) -> str:
    document = docx.Document(path)
    return "\n".join(p.text for p in document.paragraphs)


def _guess_name(text: str) -> str:
    # Heuristic: first non-empty line that isn't an email/phone/URL is
    # usually the candidate's name on most resume templates.
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if EMAIL_RE.search(line) or "http" in line.lower():
            continue
        if len(line.split()) <= 5:
            return line
        break
    return ""


def _split_sections(text: str) -> dict:
    lines = text.splitlines()
    sections = {}
    current_key = "header"
    buffer = []

    def flush():
        if buffer:
            sections.setdefault(current_key, "")
            sections[current_key] += "\n".join(buffer) + "\n"

    for line in lines:
        stripped = line.strip().lower().rstrip(":")
        matched_key = None
        for key, aliases in SECTION_HEADERS.items():
            if stripped in aliases:
                matched_key = key
                break
        if matched_key:
            flush()
            buffer = []
            current_key = matched_key
        else:
            buffer.append(line)
    flush()
    return sections


def parse_resume(path: str) -> ParsedResume:
    """Parse a single resume file (.pdf or .docx) into structured fields."""
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        text = _extract_text_pdf(path)
    elif ext == ".docx":
        text = _extract_text_docx(path)
    else:
        raise ValueError(f"Unsupported resume format: {ext}")

    email_match = EMAIL_RE.search(text)
    phone_match = PHONE_RE.search(text)

    return ParsedResume(
        filename=Path(path).name,
        raw_text=text,
        name=_guess_name(text),
        email=email_match.group(0) if email_match else "",
        phone=phone_match.group(0) if phone_match else "",
        sections=_split_sections(text),
    )


def parse_resumes_in_folder(folder: str) -> list[ParsedResume]:
    """Batch-parse every .pdf/.docx resume in a folder."""
    results = []
    for path in Path(folder).glob("*"):
        if path.suffix.lower() in (".pdf", ".docx"):
            results.append(parse_resume(str(path)))
    return results
