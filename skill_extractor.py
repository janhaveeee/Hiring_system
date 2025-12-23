def extract_skills(text, skills):
    text = text.lower()
    found = []
    for skill in skills:
        if skill in text:
            found.append(skill)
    return list(set(found))
