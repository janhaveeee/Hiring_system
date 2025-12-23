from embedder import embed_text
from scorer import calculate_similarity

def matching_agent(resume, jd):
    matched = set(resume["skills"]).intersection(set(jd["skills"]))

    skill_score = (
        (len(matched) / len(jd["skills"])) * 100
        if jd["skills"] else 0
    )

    semantic_score = calculate_similarity(
        embed_text(resume["text"]),
        embed_text(jd["text"])
    )

    final_score = (0.7 * skill_score) + (0.3 * semantic_score)

    return {
        "matched_skills": matched,
        "skill_score": skill_score,
        "semantic_score": semantic_score,
        "final_score": final_score
    }
