from resume_parser import extract_resume_text
from skill_extractor import extract_skills
from skills import SKILLS

def resume_agent(resume_file):
    text = extract_resume_text(resume_file)
    skills = extract_skills(text, SKILLS)
    return {
        "text": text,
        "skills": skills
    }
