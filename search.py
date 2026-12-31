"""Data loading, chunking and cosine-similarity search."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS = ROOT / "data" / "embeddings.npy"


def data_file():
    real = ROOT / "data" / "chunks.json"
    return real if real.exists() else ROOT / "data" / "sample_chunks.json"


def clean(text):
    # Drop the scraped front matter ('--- title: ... ---') and extra whitespace
    text = re.sub(r"^---\s.*?\s---(\s|$)", "", text.strip(), flags=re.S)
    return " ".join(text.split())


def split(text, size=150, overlap=30):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size])
            for i in range(0, max(len(words) - overlap, 1), step) if words]


def load_chunks(path=None):
    records = json.loads(Path(path or data_file()).read_text(encoding="utf-8"))
    chunks = []
    for record in records:
        url = record.get("url", "").removesuffix("/None")
        for piece in split(clean(record.get("content", ""))):
            chunks.append({"title": record.get("title", "Untitled"),
                           "url": url, "content": piece})
    return chunks


def embed(model, texts):
    return np.asarray(model.encode(texts, normalize_embeddings=True), dtype="float32")


def search(query_vector, vectors, chunks, k=5):
    scores = vectors @ query_vector
    results, seen = [], set()
    for i in np.argsort(-scores):
        key = chunks[i]["content"]
        if key in seen:
            continue
        seen.add(key)
        results.append({**chunks[i], "score": float(scores[i])})
        if len(results) == k:
            break
    return results
