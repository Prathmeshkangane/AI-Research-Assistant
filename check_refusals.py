import json
a = json.load(open("evaluation/results/faith_answers.json", encoding="utf-8"))
l = json.load(open("evaluation/results/faith_labels.json", encoding="utf-8"))
keys = ("do not contain", "does not contain", "no mention", "insufficient", "couldn't find")
for x in a:
    if any(k in x["answer"].lower() for k in keys):
        print(x["id"], "| label:", l.get(x["id"], {}).get("label"), "|", x["answer"][:80].replace("\n", " "))