import streamlit as st
from sentence_transformers import SentenceTransformer

from rag import generate, wiki_chunks
from search import MODEL_NAME, embed, search

st.title("Ask about Random Forests")
st.caption("RAG over Wikipedia (text licensed CC BY-SA 4.0)")


@st.cache_resource(show_spinner="Loading article and model...")
def load():
    model = SentenceTransformer(MODEL_NAME)
    chunks = wiki_chunks()
    return model, chunks, embed(model, [c["content"] for c in chunks])


model, chunks, vectors = load()

with st.form("ask"):
    question = st.text_input("Your question", max_chars=500)
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    passages = search(embed(model, [question])[0], vectors, chunks, k=4)
    try:
        with st.spinner("Writing an answer..."):
            st.write(generate(question, passages, st.secrets["GROQ_API_KEY"]))
    except Exception:
        st.error("Couldn't generate an answer. Check the key or try again later.")
    with st.expander("Retrieved passages"):
        for i, p in enumerate(passages, 1):
            st.markdown(f"**[{i}]** [{p['title']}]({p['url']})")
            st.text(p["content"])
