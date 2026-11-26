from copy import deepcopy

import pytest

from viqa.data.chunking import chunk_by_structure
from viqa.data.quyche import parse_structure
from viqa.data.quyche_qa import build_qrels, validate_questions


def question() -> dict:
    return {
        "qid": "q1",
        "question": "Cần bao nhiêu tín chỉ?",
        "answer": "120",
        "answerable": True,
        "article_refs": ["Điều 1, Khoản 2"],
        "type": "so_lieu",
        "author": "tv2",
    }


def articles() -> list[dict]:
    return parse_structure(
        [
            {
                "page": 1,
                "text": (
                    "Chương I\nĐiều 1. Tín chỉ\nNội dung chung.\n"
                    "1. Yêu cầu học tập\na) Học lý thuyết\n"
                    "b) Học thực hành\n2. Tối thiểu 120 tín chỉ."
                ),
            }
        ],
        "demo",
    )


@pytest.mark.parametrize("max_words", [10, 300])
def test_clause_reference_works_for_short_and_split_articles(max_words):
    corpus = chunk_by_structure(articles(), max_words)
    qrels = build_qrels([question()], corpus)
    assert qrels[0]["pids"] == [corpus[-1]["pid"]]
    assert "120" in corpus[-1]["text"]
    assert "Nội dung chung." in corpus[-1]["text"]


def test_point_lines_survive_unpunctuated_pdf_lines():
    assert [p["label"] for p in articles()[0]["clauses"][0]["points"]] == ["a", "b"]


def test_invalid_and_ambiguous_refs_fail():
    corpus = chunk_by_structure(articles())
    other = deepcopy(corpus[0])
    other.update(pid="other", doc_id="other")
    with pytest.raises(ValueError, match="mơ hồ"):
        build_qrels([question()], [*corpus, other])
    row = question()
    row["article_refs"] = ["Điều 999"]
    with pytest.raises(ValueError, match="tham chiếu"):
        build_qrels([row], corpus)


def test_duplicate_text_and_boolean_string_rejected():
    row = question()
    with pytest.raises(ValueError, match="trùng"):
        validate_questions([row, {**row, "qid": "q2"}])
    with pytest.raises(ValueError, match="bool"):
        validate_questions([{**row, "answerable": "false"}])


def test_unanswerable_has_no_gold_and_small_set_is_not_benchmark():
    row = {**question(), "answerable": False, "answer": "", "article_refs": [], "type": "khong_co"}
    assert build_qrels([row], [])[0]["pids"] == []
    assert validate_questions([row])["ready_for_benchmark"] is False
