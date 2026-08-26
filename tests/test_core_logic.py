"""
Sanity tests for parsing/extraction/scoring logic that doesn't require
downloading the sentence-transformer model (no network in this sandbox).
Run the semantic-matching path separately once you have network/model
access: `python -c "from src.matching.semantic_matcher import semantic_similarity; ..."`
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.parsing.jd_parser import parse_job_description
from src.extraction.skill_extractor import SkillExtractor
from src.matching.tfidf_matcher import tfidf_similarity
from src.scoring.skill_gap import analyze_skill_gap
from src.scoring.resume_quality import score_resume_quality

SAMPLE_RESUME = """
Anand Kumar
anand@example.com | 9876543210

Education
B.Tech Computer Science (AI & ML), Joy University

Experience
AI/ML Intern at Acmegrade in collaboration with IIT Patna. Built predictive
models using scikit-learn and pandas for classification tasks.

Projects
Built an NLP sentiment analysis pipeline using Python and NLTK.
Developed a SQL-based reporting dashboard for internship data.

Skills
Python, Machine Learning, SQL, NLP, Data Visualization, Git
"""

SAMPLE_JD = """
We are looking for a Machine Learning Engineer.

Requirements:
- 2+ years of experience in machine learning
- Strong Python programming skills
- Experience with Docker and AWS
- Familiarity with PyTorch
- SQL for data querying

Preferred:
- Experience with Kubernetes
- Bachelor's degree in Computer Science
"""

def test_jd_parsing():
    jd = parse_job_description(SAMPLE_JD)
    assert jd.min_experience_years == 2
    assert "docker" in jd.required_text.lower()
    print("JD parsing OK ->", jd.min_experience_years, "yrs min")

def test_skill_extraction():
    extractor = SkillExtractor()
    resume_skills = extractor.extract_skill_set(SAMPLE_RESUME)
    jd_skills = extractor.extract_skill_set(SAMPLE_JD)
    print("Resume skills:", resume_skills)
    print("JD skills:", jd_skills)
    assert "Python" in resume_skills
    assert "Docker" in jd_skills
    return resume_skills, jd_skills

def test_skill_gap(resume_skills, jd_skills):
    gap = analyze_skill_gap(resume_skills, jd_skills)
    print("Matched:", gap.matched)
    print("Missing:", gap.missing)
    print("Match ratio:", gap.match_ratio)
    print("Suggestions:", gap.suggestions)
    assert "Python" in gap.matched
    assert "Docker" in gap.missing

def test_tfidf():
    score = tfidf_similarity(SAMPLE_RESUME, SAMPLE_JD)
    print("TF-IDF similarity:", round(score, 3))
    assert 0.0 <= score <= 1.0

def test_resume_quality():
    from src.parsing.resume_parser import _split_sections
    sections = _split_sections(SAMPLE_RESUME)
    extractor = SkillExtractor()
    skills = extractor.extract_skill_set(SAMPLE_RESUME)
    q = score_resume_quality(sections, skills)
    print("Quality score:", q)
    assert 0 <= q.overall <= 100

if __name__ == "__main__":
    test_jd_parsing()
    resume_skills, jd_skills = test_skill_extraction()
    test_skill_gap(resume_skills, jd_skills)
    test_tfidf()
    test_resume_quality()
    print("\nAll sanity checks passed.")
