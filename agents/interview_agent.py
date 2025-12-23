from transformers import pipeline

# Lightweight, CPU-friendly model
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-small"
)

def interview_agent(missing_skills):
    if not missing_skills:
        return [
            "Explain a system you designed and how you optimized its performance.",
            "How do you evaluate and improve machine learning models?",
            "Describe a challenging ML problem you solved."
        ]

    prompt = f"""
You are a technical interviewer.

Generate 3 clear, specific technical interview questions
to evaluate a candidate on the following skills:

Skills: {", ".join(missing_skills)}

Rules:
- Each question must test real understanding
- No generic questions
- No explanations, only questions
"""

    output = generator(
        prompt,
        max_length=200,
        do_sample=False
    )

    text = output[0]["generated_text"]

    # ✅ FIXED CLEANING LOGIC
    questions = []
    for line in text.split("\n"):
        line = line.strip()

        # remove numbering like "1." or "-"
        line = line.lstrip("0123456789.- ").strip()

        if len(line) > 5:
            questions.append(line)

    return questions[:3]
