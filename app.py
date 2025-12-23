import streamlit as st

# ===== AGENTS =====
from agents.resume_agent import resume_agent
from agents.jd_agent import jd_agent
from agents.matching_agent import matching_agent
from agents.interview_agent import interview_agent

# ===== CORE UTILS =====
from embedder import embed_text
from rag_store import add_resume, retrieve_top_k, resume_texts

# =============================
# Streamlit Page Config
# =============================
st.set_page_config(
    page_title="NeuroHire",
    layout="wide"
)

# =============================
# Utility Functions
# =============================
def normalize_score(score):
    """
    Converts numpy/torch float -> Python float
    Ensures value is between 0 and 1
    """
    try:
        score = float(score)  # 🔥 CRITICAL FIX
    except Exception:
        return 0.0

    if score > 1:
        score = score / 100

    return max(0.0, min(score, 1.0))

# =============================
# Custom CSS
# =============================
st.markdown("""
<style>
.main { background-color: #f8f9fb; }

h1 { color: #1f2937; font-weight: 800; }

.card {
    background-color: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 24px;
}

.score {
    font-size: 22px;
    font-weight: 700;
    color: #2563eb;
}

.skill-chip {
    display: inline-block;
    background-color: #e0e7ff;
    color: #1e3a8a;
    padding: 6px 12px;
    border-radius: 999px;
    margin: 4px 6px 4px 0;
    font-size: 13px;
}

.section-title {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 8px;
}

.question {
    background-color: #f1f5f9;
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# =============================
# Header
# =============================
st.markdown("""
<h1>🤖 NeuroHire-AI Hiring Intelligence System</h1>
<p style="color:gray; font-size:16px">
Multi-Agent AI system for resume screening, ranking, and interview question generation
</p>
""", unsafe_allow_html=True)

# =============================
# Sidebar Inputs
# =============================
st.sidebar.header("📄 Input Panel")

resume_files = st.sidebar.file_uploader(
    "Upload Multiple Resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

jd_text = st.sidebar.text_area(
    "Paste Job Description",
    height=220
)

evaluate = st.sidebar.button("🚀 Evaluate Candidates")

# =============================
# Main Logic
# =============================
if evaluate:

    if resume_files and jd_text:

        with st.spinner("Analyzing resumes and ranking candidates..."):

            # -------- JD AGENT --------
            jd_data = jd_agent(jd_text)
            jd_emb = embed_text(jd_data["text"])

            # -------- RESUME AGENT --------
            for resume_file in resume_files:
                resume_data = resume_agent(resume_file)
                resume_emb = embed_text(resume_data["text"])

                add_resume(
                    resume_emb,
                    resume_data["text"],
                    resume_data["skills"]
                )

            # -------- RAG RETRIEVAL --------
            top_indexes = retrieve_top_k(jd_emb, k=3)

            candidates = []

            # -------- MATCHING AGENT --------
            for idx in top_indexes:
                resume_data = {
                    "text": resume_texts[idx]["text"],
                    "skills": resume_texts[idx]["skills"]
                }

                result = matching_agent(resume_data, jd_data)
                candidates.append(result)

            # -------- FINAL RANKING --------
            candidates = sorted(
                candidates,
                key=lambda x: float(x.get("final_score", 0)),
                reverse=True
            )

        # =============================
        # Display Results
        # =============================
        st.subheader("🏆 Final Ranked Candidates")

        for rank, c in enumerate(candidates, start=1):

            st.markdown(f"""
            <div class="card">
                <div class="section-title">🥇 Rank {rank}</div>
                <p class="score">⭐ Final Score: {round(float(c.get('final_score', 0)), 2)}%</p>
            """, unsafe_allow_html=True)

            # SAFE progress bars
            skill_progress = normalize_score(c.get("skill_score", 0))
            semantic_progress = normalize_score(c.get("semantic_score", 0))

            st.progress(skill_progress)
            st.caption(f"Skill Match: {round(float(c.get('skill_score', 0)), 2)}%")

            st.progress(semantic_progress)
            st.caption(f"Semantic Match: {round(float(c.get('semantic_score', 0)), 2)}%")

            # Matched Skills
            st.markdown("**✅ Matched Skills**")
            matched_skills = c.get("matched_skills", [])

            skill_html = "".join(
                f"<span class='skill-chip'>{s}</span>"
                for s in matched_skills
            ) or "<i>No matched skills</i>"

            st.markdown(skill_html, unsafe_allow_html=True)

            # Interview Questions
            missing_skills = list(
                set(jd_data.get("skills", [])) - set(matched_skills)
            )

            questions = interview_agent(missing_skills)

            st.markdown("**❓ Suggested Interview Questions**")
            for q in questions[:3]:
                st.markdown(
                    f"<div class='question'>• {q}</div>",
                    unsafe_allow_html=True
                )

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.warning("⚠️ Please upload resumes and paste a Job Description.")

else:
    st.info("👈 Upload resumes and add a Job Description to start evaluation.")
