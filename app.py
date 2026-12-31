import hashlib

import numpy as np
import pytesseract
import streamlit as st
from PIL import Image
from sentence_transformers import SentenceTransformer

from search import EMBEDDINGS, MODEL_NAME, data_file, embed, load_chunks, search

st.set_page_config(page_title="TDS Teaching Assistant", page_icon="🎓")


@st.cache_resource(show_spinner="Loading the model and index...")
def load():
    model = SentenceTransformer(MODEL_NAME)
    chunks = load_chunks()
    # The saved file is reused only if it was built from exactly this text
    digest = hashlib.sha256("".join(c["content"] for c in chunks).encode()).hexdigest()
    stamp = EMBEDDINGS.with_suffix(".sha256")
    if EMBEDDINGS.exists() and stamp.exists() and stamp.read_text() == digest:
        vectors = np.load(EMBEDDINGS)
    else:
        vectors = embed(model, [c["content"] for c in chunks])
        np.save(EMBEDDINGS, vectors)
        stamp.write_text(digest)
    return model, chunks, vectors


st.title("TDS Teaching Assistant")
st.caption("Semantic search over course material. It returns passages, not generated answers.")
if data_file().name == "sample_chunks.json":
    st.info("Running on a small sample dataset.")

model, chunks, vectors = load()

with st.form("ask"):
    question = st.text_area("Your question", max_chars=1000)
    image = st.file_uploader("Screenshot (optional)", type=["png", "jpg", "jpeg"])
    submitted = st.form_submit_button("Search")

if submitted:
    query = question.strip()
    if image:
        if image.size > 5 * 1024 * 1024:
            st.error("Please upload an image under 5 MB.")
            st.stop()
        try:
            query = f"{query} {pytesseract.image_to_string(Image.open(image))}".strip()
        except Exception:
            st.warning("Couldn't read that screenshot, so it was ignored.")
    if not query:
        st.warning("Type a question or upload a readable screenshot.")
        st.stop()

    results = search(embed(model, [query])[0], vectors, chunks)
    if not results or results[0]["score"] < 0.3:
        st.warning("No strong match found. Try rephrasing.")
    for r in results:
        with st.container(border=True):
            st.subheader(r["title"])
            st.text(r["content"])
            st.caption(f"Similarity: {r['score']:.2f}")
            if r["url"].startswith("http"):
                st.link_button("Open source", r["url"])
