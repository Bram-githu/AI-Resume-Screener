import os
import re

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="TalentLens | AI Resume Screening",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

TECHNICAL_SKILLS = (
    "Python", "Java", "JavaScript", "TypeScript", "C#", "C++", "Go", "Rust",
    "Ruby", "PHP", "Swift", "Kotlin", "SQL", "PostgreSQL", "MySQL", "MongoDB",
    "Redis", "HTML", "CSS", "React", "Angular", "Vue", "Node.js", "Express",
    "Django", "Flask", "FastAPI", "Spring", ".NET", "AWS", "Azure", "GCP",
    "Docker", "Kubernetes", "Terraform", "Git", "Linux", "REST", "GraphQL",
    "Machine Learning", "Deep Learning", "NLP", "TensorFlow", "PyTorch",
    "scikit-learn", "pandas", "NumPy", "Data Analysis", "Power BI", "Tableau",
    "Excel", "CI/CD",
)

SOFT_SKILL_EVIDENCE = {
    "Teamwork": r"\b(?:teamwork|team player|collaborat\w*)\b",
    "Leadership": r"\b(?:leadership|led|managed|mentored|supervised)\b",
    "Communication": r"\b(?:communication|presented|presentation|client-facing)\b",
    "Problem-solving": r"\b(?:problem[ -]solving|troubleshoot\w*|resolved|debugged)\b",
}

st.markdown(
    """
    <style>
    :root {
        --ink: #132942;
        --muted: #65758b;
        --line: #e1e8f0;
        --surface: #ffffff;
        --canvas: #f3f6fa;
        --accent: #087e8b;
        --accent-soft: #e8f5f5;
    }
    html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(8, 126, 139, .07), transparent 33%),
            var(--canvas);
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] .block-container {
        max-width: 1480px;
        padding: 1.8rem 2.25rem 3.5rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #102942 0%, #102237 58%, #0c1d30 100%);
        border-right: 1px solid #263c52;
    }
    @media (min-width: 900px) {
        [data-testid="stSidebar"] {
            width: 17rem !important;
            min-width: 17rem !important;
        }
    }
    [data-testid="stSidebar"] * { color: #e8eef6; }
    [data-testid="stSidebar"] input[type="radio"] { accent-color: #4ed0c2; }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] {
        border-radius: .7rem;
        padding: .4rem .55rem;
        transition: background .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover,
    [data-testid="stSidebar"] label:has(input:checked) {
        background: rgba(78, 208, 194, .12);
    }
    [data-testid="stSidebar"] [data-testid="stMetric"] {
        background: rgba(255, 255, 255, .07);
        border: 1px solid rgba(220, 236, 248, .15);
        border-radius: .9rem;
        box-shadow: none;
    }
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] {
        color: #adbdcc !important;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }
    .brand {
        font-size: 1.28rem;
        font-weight: 780;
        letter-spacing: -.035em;
        padding: .45rem 0 .35rem;
    }
    .brand span { color: #4ed0c2; }
    .sidebar-caption {
        color: #aebdcc;
        font-size: .82rem;
        line-height: 1.55;
        margin: .15rem 0 1rem;
    }
    .sidebar-trust {
        border-top: 1px solid rgba(220, 236, 248, .15);
        margin-top: 1.2rem;
        padding-top: 1rem;
    }
    .sidebar-trust-title {
        color: #75d9cd;
        font-size: .74rem;
        font-weight: 750;
        letter-spacing: .09em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }
    .sidebar-trust-copy {
        color: #b9c6d3;
        font-size: .8rem;
        line-height: 1.55;
    }
    .eyebrow {
        color: #087e8b;
        font-size: .74rem;
        font-weight: 750;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .55rem;
    }
    .page-title {
        color: var(--ink);
        font-size: 2.3rem;
        font-weight: 760;
        letter-spacing: -.045em;
        line-height: 1.15;
        margin: 0;
    }
    .page-heading {
        align-items: center;
        display: flex;
        flex-wrap: wrap;
        gap: 1rem 2rem;
        justify-content: space-between;
    }
    .page-subtitle {
        color: var(--muted);
        font-size: 1rem;
        line-height: 1.6;
        margin-top: .55rem;
        max-width: 760px;
    }
    .trust-pill {
        align-items: center;
        background: #e6f4f2;
        border: 1px solid #c9e7e2;
        border-radius: 99px;
        color: #17695f;
        display: inline-flex;
        font-size: .78rem;
        font-weight: 650;
        gap: .45rem;
        padding: .55rem .8rem;
        white-space: nowrap;
    }
    .trust-pill span {
        background: #159384;
        border-radius: 50%;
        height: .48rem;
        width: .48rem;
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 1rem;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 8px 25px rgba(24, 47, 73, .045);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); font-weight: 750; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, .92);
        border-color: var(--line) !important;
        border-radius: 1rem;
        box-shadow: 0 7px 22px rgba(24, 47, 73, .035);
    }
    [data-testid="stForm"] {
        background: rgba(255, 255, 255, .88);
        border: 1px solid var(--line);
        border-radius: 1.1rem;
        box-shadow: 0 8px 26px rgba(24, 47, 73, .045);
        padding: 1.3rem;
    }
    [data-testid="stTextArea"] textarea {
        border: 1px solid #d6e0e9;
        border-radius: .8rem;
        background: #fff;
        line-height: 1.6;
    }
    [data-testid="stFileUploader"] section {
        border: 1px dashed #8eacb8;
        border-radius: .9rem;
        background: #f9fcfd;
    }
    .stButton > button, [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(110deg, #087e8b, #126a83);
        border: 1px solid var(--accent);
        border-radius: .75rem;
        color: #fff;
        font-weight: 650;
        min-height: 2.9rem;
        box-shadow: 0 5px 14px rgba(8, 126, 139, .18);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {
        background: linear-gradient(110deg, #066c78, #0e5d73);
        border-color: #066c78;
        color: #fff;
        box-shadow: 0 8px 19px rgba(8, 126, 139, .24);
        transform: translateY(-1px);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: .9rem;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: .85rem;
    }
    .notice {
        background: var(--accent-soft);
        border: 1px solid #cce7e6;
        border-left: 4px solid #168b8b;
        border-radius: .8rem;
        color: #31566a;
        padding: .95rem 1.1rem;
        margin: .8rem 0 1.1rem;
        font-size: .9rem;
        line-height: 1.6;
    }
    @media (max-width: 700px) {
        [data-testid="stAppViewContainer"] .block-container {
            padding: 1.5rem 1rem 3rem;
        }
        .page-title { font-size: 1.8rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def find_skills(text):
    found = []
    for skill in TECHNICAL_SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, text, flags=re.IGNORECASE):
            found.append(skill)
    return found


def find_experience(text):
    match = re.search(
        r"\b(\d+(?:\.\d+)?\+?(?:\s*[-–]\s*\d+(?:\.\d+)?\+?)?)"
        r"\s*(?:years?|yrs?)(?:\s+of)?\s+"
        r"(?:professional\s+)?(?:relevant\s+)?experience\b",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).replace(" ", "") + " years"
    return "Not explicitly stated"


def evidence_excerpt(text, pattern):
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    start = max(0, match.start() - 55)
    end = min(len(text), match.end() + 75)
    excerpt = re.sub(r"\s+", " ", text[start:end]).strip()
    if start:
        excerpt = "…" + excerpt
    if end < len(text):
        excerpt += "…"
    return excerpt


def screening_status(score):
    if score >= 70:
        return "High alignment"
    if score >= 40:
        return "Moderate alignment"
    return "Needs review"


def candidate_name(filename):
    name = os.path.splitext(filename)[0]
    return re.sub(r"[_-]+", " ", name).strip() or "Unnamed candidate"


def show_page_header(eyebrow, title, subtitle):
    st.markdown(
        '<div class="page-heading"><div>'
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<h1 class="page-title">{title}</h1>'
        f'<div class="page-subtitle">{subtitle}</div>'
        '</div><div class="trust-pill"><span></span>Human review stays in control</div></div>',
        unsafe_allow_html=True,
    )


def show_methodology():
    with st.expander("How to interpret these results", expanded=False):
        score, skills, boundaries = st.columns(3)
        with score:
            st.markdown("**Similarity score**")
            st.write(
                "TF-IDF cosine similarity compares the extracted resume text with the full "
                "job description. It measures text overlap, not hiring probability or candidate quality."
            )
        with skills:
            st.markdown("**Skill evidence**")
            st.write(
                "A skill is marked as found only when a listed technical keyword appears in "
                "the extracted resume text. “Not found” means the phrase was not detected; "
                "it does not prove the candidate lacks that skill."
            )
        with boundaries:
            st.markdown("**Human review**")
            st.write(
                "Experience and soft-skill cues are shown only when explicit text is found. "
                "Resume statements are not independently verified; review the source PDF "
                "before making a decision."
            )
        st.caption(
            "Status bands are simple review cues: high alignment ≥70%, moderate alignment "
            "40–69%, and needs review <40%. These thresholds are not validated hiring cutoffs."
        )


def candidate_table(candidates):
    rows = [
        {
            "Rank": index,
            "Candidate": candidate["name"],
            "Text similarity": f'{candidate["score"]:.2f}%',
            "Matched skills": len(candidate["matched_skills"]),
            "Not found in text": len(candidate["missing_skills"]),
            "Relevant experience": candidate["experience"],
            "Status": candidate["status"],
        }
        for index, candidate in enumerate(candidates, start=1)
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def candidate_details(candidate, rank):
    with st.expander(
        f'#{rank}  {candidate["name"]}  ·  {candidate["score"]:.2f}%  ·  {candidate["status"]}'
    ):
        st.progress(min(max(candidate["score"] / 100, 0.0), 1.0))
        st.caption(f'Source resume: {candidate["filename"]}')
        st.markdown(f'**Explicit experience found in text:** {candidate["experience"]}')
        matched, missing = st.columns(2)
        with matched:
            st.markdown("**Technical-skill evidence found**")
            if candidate["matched_skills"]:
                for skill in candidate["matched_skills"]:
                    st.markdown(f"**{skill}**")
                    excerpt = candidate.get("skill_evidence", {}).get(skill)
                    if excerpt:
                        st.caption(f'“{excerpt}”')
            else:
                st.caption("No listed job-description technical skills found.")
        with missing:
            st.markdown("**Listed skills not found in resume text**")
            if candidate["missing_skills"]:
                st.write(" · ".join(candidate["missing_skills"]))
                st.caption(
                    "These phrases were not detected in the extracted text; synonyms or "
                    "formatting may affect detection."
                )
            else:
                st.caption("All detected job-description keywords appear in the resume text.")


st.sidebar.markdown(
    '<div class="brand">Talent<span>Lens</span></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    '<div class="sidebar-caption">AI-assisted recruitment workspace</div>',
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Navigation",
    ("Screening workspace", "Candidate dashboard"),
    label_visibility="collapsed",
)
st.sidebar.markdown(
    '<div class="sidebar-trust">'
    '<div class="sidebar-trust-title">Evidence-led screening</div>'
    '<div class="sidebar-trust-copy">Scores are text-similarity signals. '
    'Skill matches show resume excerpts; a recruiter makes the decision.</div>'
    '</div>',
    unsafe_allow_html=True,
)

screening = st.session_state.get("screening")
candidate_count_metric = st.sidebar.empty()

if page == "Screening workspace":
    show_page_header(
        "Recruitment workspace",
        "Resume screening",
        "Compare candidate resumes against a role and review the evidence behind each match.",
    )
    st.write("")

    with st.form("screening_form"):
        st.markdown("#### 01 · Job description")
        job_description = st.text_area(
            "Paste the role requirements",
            height=190,
            placeholder="Add responsibilities, required skills, and experience...",
            label_visibility="collapsed",
        )
        st.caption("The full role description is used for text-similarity scoring.")
        st.markdown("#### 02 · Resume files")
        uploaded_files = st.file_uploader(
            "Upload PDF resumes",
            type=["pdf"],
            accept_multiple_files=True,
            help="Select one or more PDF resumes to screen.",
            label_visibility="collapsed",
        )
        st.caption("PDF · Multiple files · Selectable text is required for analysis")
        submitted = st.form_submit_button("Analyse resumes", use_container_width=True)

    if submitted:
        if not job_description.strip():
            st.warning("Enter a job description to screen candidates.")
        elif not uploaded_files:
            st.warning("Upload at least one PDF resume.")
        else:
            with st.spinner("Reading resumes and calculating match scores..."):
                resumes = []
                candidates = []
                unreadable_files = []

                for file in uploaded_files:
                    text = extract_text(file)
                    if text.strip():
                        resumes.append(text)
                        candidates.append(
                            {
                                "name": candidate_name(file.name),
                                "filename": file.name,
                                "text": text,
                                "experience": find_experience(text),
                                "soft_skills": {
                                    label: evidence_excerpt(text, pattern)
                                    for label, pattern in SOFT_SKILL_EVIDENCE.items()
                                },
                            }
                        )
                    else:
                        unreadable_files.append(file.name)

                if not resumes:
                    st.session_state.pop("screening", None)
                    st.error("No readable text found in the uploaded PDFs.")
                    if unreadable_files:
                        st.caption(
                            "No selectable text was extracted from: "
                            + ", ".join(unreadable_files)
                        )
                else:
                    documents = [job_description] + resumes
                    vectorizer = TfidfVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2),
                    )
                    vectors = vectorizer.fit_transform(documents)
                    scores = cosine_similarity(vectors[0:1], vectors[1:])[0]
                    job_skills = find_skills(job_description)

                    for candidate, score in zip(candidates, scores):
                        candidate["score"] = round(float(score * 100), 2)
                        candidate["matched_skills"] = [
                            skill for skill in job_skills
                            if re.search(
                                r"(?<!\w)" + re.escape(skill) + r"(?!\w)",
                                candidate["text"],
                                flags=re.IGNORECASE,
                            )
                        ]
                        candidate["missing_skills"] = [
                            skill for skill in job_skills
                            if skill not in candidate["matched_skills"]
                        ]
                        candidate["skill_evidence"] = {
                            skill: evidence_excerpt(
                                candidate["text"],
                                r"(?<!\w)" + re.escape(skill) + r"(?!\w)",
                            )
                            for skill in candidate["matched_skills"]
                        }
                        candidate["status"] = screening_status(candidate["score"])

                    candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
                    st.session_state["screening"] = {
                        "job_description": job_description,
                        "job_skills": job_skills,
                        "candidates": candidates,
                        "uploaded_count": len(uploaded_files),
                        "unreadable_files": unreadable_files,
                    }

            if st.session_state.get("screening"):
                completed_screening = st.session_state["screening"]
                st.success(
                    f'Analysis completed: {len(completed_screening["candidates"])} of '
                    f'{completed_screening["uploaded_count"]} resumes had readable text.'
                )
                if completed_screening["unreadable_files"]:
                    st.warning(
                        "Some PDFs had no selectable text and were excluded: "
                        + ", ".join(completed_screening["unreadable_files"])
                    )
                screening = st.session_state["screening"]

    screening = st.session_state.get("screening")
    if screening:
        candidates = screening["candidates"]
        average_score = sum(candidate["score"] for candidate in candidates) / len(candidates)
        st.write("")
        st.markdown("### Screening results")
        metric_columns = st.columns(3)
        metric_columns[0].metric("Candidates", len(candidates))
        metric_columns[1].metric("Average text similarity", f"{average_score:.2f}%")
        metric_columns[2].metric("Top text similarity", f'{candidates[0]["score"]:.2f}%')
        st.markdown(
            '<div class="notice">Scores show text similarity, not hiring probability. '
            'Skill cues are linked to phrases found in the extracted resume text. '
            'Review the original documents before making a decision.</div>',
            unsafe_allow_html=True,
        )
        show_methodology()
        candidate_table(candidates)
        for rank, candidate in enumerate(candidates, start=1):
            candidate_details(candidate, rank)

elif page == "Candidate dashboard":
    show_page_header(
        "Candidate insights",
        "Candidate dashboard",
        "A side-by-side view of screening results and resume evidence.",
    )
    st.write("")
    if not screening:
        st.info("Screen resumes in the workspace to see candidate insights here.")
    else:
        candidates = screening["candidates"]
        average_score = sum(candidate["score"] for candidate in candidates) / len(candidates)
        top_candidate = candidates[0]
        metric_columns = st.columns(3)
        metric_columns[0].metric("Total candidates", len(candidates))
        metric_columns[1].metric("Average matching score", f"{average_score:.2f}%")
        metric_columns[2].metric("Top-ranked candidate", top_candidate["name"])

        st.markdown("### Top-ranked candidates")
        top_columns = st.columns(min(3, len(candidates)))
        for index, candidate in enumerate(candidates[:3]):
            with top_columns[index]:
                st.markdown(f"**#{index + 1} · {candidate['name']}**")
                st.metric("Text similarity", f'{candidate["score"]:.2f}%')
                st.progress(min(max(candidate["score"] / 100, 0.0), 1.0))
                st.caption(candidate["status"])

        st.markdown("### Technical skills evidence")
        if screening["job_skills"]:
            skill_rows = []
            for skill in screening["job_skills"]:
                count = sum(
                    skill in candidate["matched_skills"]
                    for candidate in candidates
                )
                skill_rows.append({"Skill": skill, "Candidates with evidence": count})
            skill_chart = pd.DataFrame(skill_rows).set_index("Skill")
            st.bar_chart(skill_chart, width="stretch")
            st.caption(
                "Counts show explicit keyword matches in extracted text—not verified proficiency. "
                "A keyword absent from the resume may still be known by the candidate."
            )
        else:
            st.info(
                "No skills from the built-in technical keyword list were found in the job "
                "description. The matching scores still use the full job-description text."
            )

        st.markdown("### Candidate comparison")
        show_methodology()
        candidate_table(candidates)

        st.markdown("### Soft-skills evidence in resumes")
        st.caption(
            "These are resume text excerpts containing related terms, not assessments of "
            "personality or actual communication ability."
        )
        for rank, candidate in enumerate(candidates, start=1):
            with st.expander(f'#{rank} · {candidate["name"]}'):
                found_evidence = False
                for label, excerpt in candidate["soft_skills"].items():
                    if excerpt:
                        found_evidence = True
                        st.markdown(f"**{label}**")
                        st.caption(f'“{excerpt}”')
                if not found_evidence:
                    st.caption("No matching soft-skills evidence terms were found in the text.")

active_screening = st.session_state.get("screening")
candidate_count_metric.metric(
    "Candidates in latest scan",
    len(active_screening["candidates"]) if active_screening else 0,
)
