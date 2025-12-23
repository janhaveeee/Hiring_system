from jd_parser import clean_jd_text
from skill_extractor import extract_skills
from skills import SKILLS

def jd_agent(jd_text):
    clean_text = clean_jd_text(jd_text)
    skills = extract_skills(clean_text, SKILLS)
    return {
        "text": clean_text,
        "skills": skills
    }
