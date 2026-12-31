"""Recall@5 and MRR over eval/questions.json: python evaluate.py"""
import json

from sentence_transformers import SentenceTransformer

from search import MODEL_NAME, ROOT, embed, load_chunks, search

model = SentenceTransformer(MODEL_NAME)
chunks = load_chunks()
vectors = embed(model, [c["content"] for c in chunks])
questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

hits, reciprocal = 0, 0.0
for q in questions:
    urls = [r["url"] for r in search(embed(model, [q["question"]])[0], vectors, chunks)]
    if q["url"] in urls:
        hits += 1
        reciprocal += 1 / (urls.index(q["url"]) + 1)
    else:
        print("Missed:", q["question"])

n = len(questions)
print(f"Questions: {n}  Recall@5: {hits / n:.2f}  MRR@5: {reciprocal / n:.2f}")
