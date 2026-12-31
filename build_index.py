"""Precompute embeddings so the app starts quickly: python build_index.py"""
import numpy as np
from sentence_transformers import SentenceTransformer

from search import EMBEDDINGS, MODEL_NAME, embed, load_chunks

chunks = load_chunks()
vectors = embed(SentenceTransformer(MODEL_NAME), [c["content"] for c in chunks])
np.save(EMBEDDINGS, vectors)
print(f"Saved {len(chunks)} embeddings to {EMBEDDINGS}")
