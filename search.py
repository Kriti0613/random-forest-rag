"""Text chunking and cosine-similarity search."""
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"


def clean(text):
    return " ".join(text.split())


def split(text, size=150, overlap=30):
    words = text.split()
    return [" ".join(words[i:i + size])
            for i in range(0, max(len(words) - overlap, 1), size - overlap)
            if words]


def embed(model, texts):
    return np.asarray(model.encode(texts, normalize_embeddings=True), dtype="float32")


def search(query_vector, vectors, chunks, k=4):
    order = np.argsort(-(vectors @ query_vector))[:k]
    return [chunks[i] for i in order]
