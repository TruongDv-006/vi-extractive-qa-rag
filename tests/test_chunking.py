from pathlib import Path

from viqa.data.chunking import chunk_by_structure
from viqa.data.quyche import parse_structure


def test_parse_and_chunk_structure_fixture() -> None:
    text = Path("tests/fixtures/quyche_snippet.txt").read_text(encoding="utf-8")
    articles = parse_structure([{"page": 1, "text": text}], "quy-che-demo")

    assert len(articles) == 2
    assert articles[0]["chapter"] == "Chương I"
    assert articles[0]["number"] == "2"
    assert len(articles[0]["clauses"]) == 2

    chunks = chunk_by_structure(articles, max_words=20)
    assert [chunk["pid"] for chunk in chunks[:2]] == [
        "quyche:quy-che-demo:dieu-2:khoan-1",
        "quyche:quy-che-demo:dieu-2:khoan-2",
    ]
    assert all(chunk["text"].startswith("Điều ") for chunk in chunks)


def test_short_article_stays_one_chunk() -> None:
    article = {
        "document_id": "demo",
        "chapter": "Chương I",
        "number": "1",
        "title": "Phạm vi",
        "page_start": 1,
        "preamble": [],
        "clauses": [{"number": "1", "text": "Một quy định ngắn.", "points": []}],
    }
    chunks = chunk_by_structure([article], max_words=300)

    assert len(chunks) == 1
    assert chunks[0]["pid"] == "quyche:demo:dieu-1"
    assert chunks[0]["meta"]["article_number"] == "1"
