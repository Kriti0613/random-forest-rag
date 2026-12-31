import requests

from search import clean, split

TITLES = ["Random forest"]  # add more article titles here


def wiki_chunks():
    chunks = []
    for title in TITLES:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "prop": "extracts", "explaintext": 1,
                    "titles": title, "redirects": 1, "format": "json",
                    "formatversion": 2},
            headers={"User-Agent": "rag-portfolio-demo (github.com/Kriti0613)"},
            timeout=20)
        r.raise_for_status()
        page = r.json()["query"]["pages"][0]
        url = "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_")
        chunks += [{"title": page["title"], "url": url, "content": piece}
                   for piece in split(clean(page["extract"]))]
    return chunks


def generate(question, passages, api_key):
    context = "\n\n".join(f"[{i}] {p['content']}" for i, p in enumerate(passages, 1))
    system = ("Answer using only the numbered passages and cite them like [1]. "
              "If they don't contain the answer, say you don't know.")
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "openai/gpt-oss-20b", "reasoning_effort": "low",
              "messages": [
                  {"role": "system", "content": system},
                  {"role": "user",
                   "content": f"Passages:\n{context}\n\nQuestion: {question}"}]},
        timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
