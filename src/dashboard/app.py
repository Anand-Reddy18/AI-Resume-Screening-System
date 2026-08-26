"""
Recruiter Dashboard (Streamlit)
--------------------------------
Run with: streamlit run src/dashboard/app.py

Upload a job description and one or more resumes, and get:
- A ranked candidate table (TF-IDF, semantic, skill-match, final score)
- A traditional-vs-semantic comparison chart
- Per-candidate skill-gap breakdown and explainable score

Note on Streamlit reruns: Streamlit re-executes this whole script on every
widget interaction (e.g. changing the candidate dropdown). Matching results
are stored in st.session_state so they survive those reruns instead of
being recomputed (or lost) every time you touch an unrelated widget.
"""
import sys
from pathlib import Path

# Allow running via `streamlit run` from the project root without a
# package install step.
sys.path.append(str(Path(__file__).resolve().parents[2]))

import tempfile

import pandas as pd
import plotly.express as px
import streamlit as st

from src.parsing.resume_parser import parse_resume
from src.parsing.jd_parser import parse_job_description
from src.extraction.skill_extractor import SkillExtractor
from src.scoring.explainable_score import rank_candidates
from src.scoring.resume_quality import score_resume_quality

st.set_page_config(page_title="AI Resume Screening & Job Matching", layout="wide")
st.title("AI Resume Screening & Job Matching System")

# --- Initialize persistent state ---
if "results" not in st.session_state:
    st.session_state.results = None
if "quality_scores" not in st.session_state:
    st.session_state.quality_scores = None
if "names" not in st.session_state:
    st.session_state.names = None

with st.sidebar:
    st.header("1. Job Description")
    jd_text_input = st.text_area("Paste the job description", height=250)

    st.header("2. Resumes")
    uploaded_files = st.file_uploader(
        "Upload resumes (PDF/DOCX)", type=["pdf", "docx"], accept_multiple_files=True
    )
    run_button = st.button("Run Matching", type="primary")

# --- Only recompute matching when the button is actually clicked ---
if run_button:
    if not jd_text_input.strip():
        st.error("Please paste a job description.")
        st.stop()
    if not uploaded_files:
        st.error("Please upload at least one resume.")
        st.stop()

    jd = parse_job_description(jd_text_input)

    parsed_resumes = {}
    quality_scores = {}
    extractor = SkillExtractor()

    with st.spinner("Parsing resumes..."):
        for uf in uploaded_files:
            suffix = Path(uf.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.read())
                tmp_path = tmp.name
            parsed = parse_resume(tmp_path)
            parsed_resumes[uf.name] = parsed
            quality_scores[uf.name] = score_resume_quality(
                parsed.sections, extractor.extract_skill_set(parsed.raw_text)
            )

    with st.spinner("Matching resumes against job description..."):
        resume_texts = {rid: r.raw_text for rid, r in parsed_resumes.items()}
        names = {rid: (r.name or rid) for rid, r in parsed_resumes.items()}
        results = rank_candidates(
            resumes=resume_texts,
            jd_text=jd.raw_text,
            jd_required_skills_text=jd.required_text,
            names=names,
        )

    # Persist across reruns (e.g. when the candidate dropdown changes)
    st.session_state.results = results
    st.session_state.quality_scores = quality_scores
    st.session_state.names = names

# --- Render from session_state, not from the button click directly ---
if st.session_state.results is not None:
    results = st.session_state.results
    quality_scores = st.session_state.quality_scores
    names = st.session_state.names

    st.header("Ranked Candidates")
    df = pd.DataFrame([
        {
            "Rank": i + 1,
            "Candidate": r.candidate_name,
            "Final Score": f"{r.final_score * 100:.0f}%",
            "TF-IDF": f"{r.tfidf_score * 100:.0f}%",
            "Semantic": f"{r.semantic_score * 100:.0f}%",
            "Skill Match": f"{r.skill_match_score * 100:.0f}%",
        }
        for i, r in enumerate(results)
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.header("Traditional NLP vs Semantic AI")
    chart_df = pd.DataFrame([
        {"Candidate": r.candidate_name, "Mode": "TF-IDF (Traditional)", "Score": r.tfidf_score * 100}
        for r in results
    ] + [
        {"Candidate": r.candidate_name, "Mode": "Semantic AI", "Score": r.semantic_score * 100}
        for r in results
    ])
    fig = px.bar(chart_df, x="Candidate", y="Score", color="Mode", barmode="group",
                 title="Score comparison by matching mode")
    st.plotly_chart(fig, use_container_width=True)

    st.header("Candidate Detail")
    selected = st.selectbox("Select a candidate", [r.candidate_name for r in results], key="candidate_select")
    match = next(r for r in results if r.candidate_name == selected)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"{match.final_score * 100:.0f}% Match")
        st.markdown("**Strengths:**")
        for p in match.positives:
            st.markdown(f"- ✅ {p}")
        st.markdown("**Gaps:**")
        for n in match.negatives:
            st.markdown(f"- ❌ {n}")

    with col2:
        st.subheader("Skill Gap")
        st.markdown(("**Matched:** " + ", ".join(match.skill_gap.matched)) if match.skill_gap.matched else "**Matched:** none detected")
        st.markdown(("**Missing:** " + ", ".join(match.skill_gap.missing)) if match.skill_gap.missing else "**Missing:** none — full coverage")
        if match.skill_gap.suggestions:
            st.markdown("**Suggestions:**")
            for s in match.skill_gap.suggestions:
                st.markdown(f"- {s}")

    st.subheader("Resume Quality Breakdown")
    q_key = next((k for k, v in names.items() if v == match.candidate_name), None)
    if q_key:
        q = quality_scores[q_key]
        qcol1, qcol2, qcol3, qcol4, qcol5 = st.columns(5)
        qcol1.metric("Skills", q.skills)
        qcol2.metric("Experience", q.experience)
        qcol3.metric("Projects", q.projects)
        qcol4.metric("Keywords", q.keywords)
        qcol5.metric("Completeness", q.completeness)
        st.progress(q.overall / 100, text=f"Overall Resume Score: {q.overall}/100")
else:
    st.info("Paste a job description and upload resumes in the sidebar, then click **Run Matching**.")