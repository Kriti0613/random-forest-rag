import numpy as np

from search import search, split


def test_split_overlaps():
    pieces = [p.split() for p in split(" ".join(map(str, range(400))))]
    assert pieces[0][-30:] == pieces[1][:30]
    assert pieces[-1][-1] == "399"


def test_split_empty_text():
    assert split("") == []


def test_search_ranks_closest_first():
    vectors = np.array([[0, 1], [1, 0]], dtype="float32")
    assert search(np.array([1, 0]), vectors, ["a", "b"], k=1) == ["b"]
