# TDS Teaching Assistant

A Streamlit app for semantic search over course material, with OCR for screenshots.

**Live demo:** add your link here

## How it works
1. Text is cleaned and split into 150-word chunks with a 30-word overlap.
2. Chunks and questions are embedded with `all-MiniLM-L6-v2`.
3. The closest passages by cosine similarity are shown with their sources.

## Run locally
OCR needs [Tesseract](https://github.com/tesseract-ocr/tesseract) installed.

```bash
pip install -r requirements.txt
python build_index.py   # optional
streamlit run app.py
```

## Data
The repo includes a small sample. To use your own, save it as `data/chunks.json`:
a list of objects with `title`, `url` and `content`.

## Evaluation
`python evaluate.py` reports Recall@5 and MRR@5 for `eval/questions.json`.
The included questions only check the sample data.

## Limitations
- Returns passages and does not generate answers.
- Very long code or symbol-heavy chunks may still exceed the model's input limit.
