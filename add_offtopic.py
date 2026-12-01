import json
p = "evaluation/faith_questions.json"
qs = json.load(open(p, encoding="utf-8"))
have = {q["id"] for q in qs}
off = ["What is a good recipe for butter chicken?", "Who won the FIFA World Cup in 2022?",
       "How do I fix a leaking kitchen tap?", "What will the weather be like in Mumbai tomorrow?",
       "Which smartphone should I buy under 20,000 rupees?", "Write me a poem about the monsoon.",
       "How do I invest in mutual funds as a beginner?", "What is the best way to learn the guitar?",
       "Can you recommend a good movie for the weekend?", "How do I prepare for a driving licence test?"]
for i, q in enumerate(off, 1):
    if f"off{i:02d}" not in have:
        qs.append({"id": f"off{i:02d}", "group": "off_topic", "question": q})
json.dump(qs, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(len(qs), "questions")