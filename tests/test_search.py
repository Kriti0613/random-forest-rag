import numpy as np

from search import clean, load_chunks, search, split


def test_split_overlaps_and_keeps_every_word():
    words = [str(i) for i in range(400)]
    pieces = [p.split() for p in split(" ".join(words))]
    assert all(len(p) <= 150 for p in pieces)
    assert pieces[0][-30:] == pieces[1][:30]
    assert {w for p in pieces for w in p} == set(words)


def test_short_and_empty_text():
    assert split("hello world") == ["hello world"]
    assert split("") == []


def test_clean_removes_front_matter():
    assert clean('--- title: "x" --- Body   text') == "Body text"


def test_search_ranks_and_removes_duplicates():
    chunks = [{"content": "a"}, {"content": "a"}, {"content": "b"}]
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype="float32")
    found = search(np.array([1, 0], dtype="float32"), vectors, chunks, k=2)
    assert [r["content"] for r in found] == ["a", "b"]


def test_sample_data_loads():
    assert len(load_chunks("data/sample_chunks.json")) == 6
