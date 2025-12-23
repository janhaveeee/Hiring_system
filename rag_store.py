import faiss
import numpy as np

DIMENSION = 384  # all-MiniLM-L6-v2 embedding size
index = faiss.IndexFlatL2(DIMENSION)

resume_texts = []
resume_skills_list = []

resume_texts = []

def add_resume(embedding, resume_text, resume_skills):
    index.add(np.array([embedding]).astype("float32"))
    resume_texts.append({
        "text": resume_text,
        "skills": resume_skills
    })

def retrieve_top_k(jd_embedding, k=3):
    D, I = index.search(
        np.array([jd_embedding]).astype("float32"),
        k
    )
    return I[0]
