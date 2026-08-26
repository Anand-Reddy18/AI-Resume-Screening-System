# AI Resume Screening & Job Matching System

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # only needed if you extend skill_extractor with spaCy NER
```

The first run of `semantic_matcher.py` downloads `all-MiniLM-L6-v2` from
Hugging Face (~90MB) — needs network access once, then it's cached locally.

## Running

```bash
streamlit run src/dashboard/app.py
```

## Running tests

```bash
python tests/test_core_logic.py
```
This covers everything except the semantic matcher (no network in some
sandboxes) — test that path separately once you have model access.

## Architecture

```
Resume (PDF/DOCX) ─┐
                    ├─► Parser ─► Sections (education/experience/projects/skills)
JD (text)          ─┘

Sections ─► Skill Extractor (taxonomy-based) ─► Skill Set

Resume Text + JD Text ─┬─► TF-IDF + Cosine Similarity (Mode 1: baseline)
                        └─► Sentence-BERT Embeddings + Cosine Similarity (Mode 2: semantic)

Resume Skills + JD Skills ─► Skill Gap Analysis ─► matched / missing / suggestions

(TF-IDF, Semantic, Skill Match) ─► Weighted Composite Score ─► Explainable Report
                                                              ─► Ranked Dashboard
```

## Design decisions worth knowing for a demo/interview

- **Two matching modes, side by side.** TF-IDF is a transparent baseline;
  Sentence-BERT catches conceptual matches TF-IDF misses (e.g. "built
  predictive models using scikit-learn" → "machine learning experience").
  Showing both — not just the final blended score — is the strongest
  technical talking point in this project.
- **Skill extraction is taxonomy-based, not pure NER or pure embeddings.**
  `data/skill_taxonomy/skills.json` maps canonical skills to aliases/synonyms.
  This keeps skill-gap output traceable: every matched/missing skill points
  back to an exact phrase, which is what makes the "why" report credible.
  Expand this file as you encounter more skill vocabulary.
- **Suggestions are templated, not LLM-generated.** Fast, deterministic,
  and honest to describe that way — don't oversell this part as "AI-generated."
- **Scoring weights are explicit constants** in `scoring/explainable_score.py`
  (`WEIGHT_TFIDF`, `WEIGHT_SEMANTIC`, `WEIGHT_SKILL`) so the final score is
  easy to justify and tune, not a black box.

## Known limitations / next steps

- Section-splitting in `resume_parser.py` is heuristic (keyword-based
  headers) — resumes with unconventional layouts may parse imperfectly.
  Worth testing against a variety of real templates and expanding
  `SECTION_HEADERS` as needed.
- Experience-year extraction is regex-based and only looks at the JD;
  extracting the candidate's actual years of experience from resume text
  is not yet implemented (currently a manual/optional input in the scorer).
- No persistence layer — every run is stateless. Add a small SQLite/JSON
  store if you want to keep historical rankings across sessions.
