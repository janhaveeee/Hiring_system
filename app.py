import streamlit as st
from resume_parser import extract_resume_text
from jd_parser import clean_jd_text
from skills import SKILLS
from skill_extractor import extract_skills
from embedder import embed_text
from scorer import calculate_similarity
from rag_store import add_resume, retrieve_top_k, resume_skills_list

st.set_page_config(page_title="AI Hiring Intelligence System")

st.title("🤖 AI Hiring Intelligence System")

resume_files = st.file_uploader(
    "Upload Multiple Resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

jd_text = st.text_area("Paste Job Description")

if st.button("Evaluate Candidates"):
    if resume_files and jd_text:
        # 🔹 Clean JD
        jd_clean = clean_jd_text(jd_text)
        jd_emb = embed_text(jd_clean)
        jd_skills = extract_skills(jd_clean, SKILLS)

        # 🔹 Add all resumes to FAISS
        for resume_file in resume_files:
            resume_text = extract_resume_text(resume_file)
            resume_emb = embed_text(resume_text)
            resume_skills = extract_skills(resume_text, SKILLS)

            add_resume(resume_emb, resume_text, resume_skills)

        # 🔹 Retrieve top 3 candidates
        top_indexes = retrieve_top_k(jd_emb, k=3)

        st.subheader("🏆 Top Candidate Rankings")

        for rank, idx in enumerate(top_indexes, start=1):
            candidate_skills = resume_skills_list[idx]
            matched_skills = set(candidate_skills).intersection(set(jd_skills))

            skill_score = (
                (len(matched_skills) / len(jd_skills)) * 100
                if jd_skills else 0
            )

            st.markdown(f"### Rank {rank}")
            st.write("✅ Matched Skills:", list(matched_skills))
            st.write(f"📊 Skill Match Score: {round(skill_score, 2)}%")

    else:
        st.warning("Please upload resumes and Job Description")
