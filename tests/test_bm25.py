from pathlib import Path

import pytest

from viqa.retrieval.bm25 import BM25Retriever


def test_bm25_ranking_score_and_roundtrip(
    tiny_corpus: list[dict[str, str]], tmp_path: Path
) -> None:
    retriever = BM25Retriever(k1=1.5, b=0.75)
    retriever.build(tiny_corpus)
    hits = retriever.search("thủ đô hà nội", k=3)
    assert hits[0].pid == "p1"
    assert hits[0].score == pytest.approx(4.143, abs=0.01)
    assert retriever.search("hà nội")[0].score == retriever.search("hà hà nội")[0].score
    assert retriever.search("từchưatừngcó", k=3) == []
    assert retriever.search("", k=3) == []
    retriever.save(tmp_path / "index")
    loaded = BM25Retriever.load(tmp_path / "index")
    assert loaded.stopwords is False
    assert loaded.search("hà nội")[0] == retriever.search("hà nội")[0]
