# Random Forest RAG Assistant

Ask questions about random forests and get answers with cited Wikipedia passages.

**[Live demo](https://random-forest-rag.streamlit.app/)**

## How it works
1. Fetches the Wikipedia article and splits it into overlapping chunks.
2. Embeds them with `all-MiniLM-L6-v2`.
3. Retrieves the 4 passages closest to your question.
4. Asks `gpt-oss-20b` (via Groq) to answer from those passages, with citations.

## Run locally
Add `GROQ_API_KEY = "your-key"` to `.streamlit/secrets.toml`, then:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests
```bash
pip install pytest
python -m pytest
```

## Limitations
- Covers one article, and answers can still be wrong.
- Retrieval and answer quality have not been formally evaluated.

## Credits
Text from [Wikipedia](https://en.wikipedia.org/wiki/Random_forest), licensed CC BY-SA 4.0.
