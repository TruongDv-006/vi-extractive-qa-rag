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
    row = {
        **question(),
        "answerable": False,
        "answer": "",
        "article_refs": [],
        "type": "khong_co",
    }
    assert build_qrels([row], [])[0]["pids"] == []
    assert validate_questions([row])["ready_for_benchmark"] is False


def test_source_audit_is_bound_to_data_source_and_evidence():
    from viqa.data.quyche_qa import audit_questions, questions_fingerprint

    corpus = chunk_by_structure(articles())
    rows = [question()]
    fingerprint = questions_fingerprint(rows)
    audit = {
        "status": "source_checked",
        "dataset_sha256": fingerprint,
        "source_sha256": "pdf",
        "records": [
            {
                "qid": "q1",
                "gold_pids": [corpus[0]["pid"]],
                "answer_check": "literal_in_gold",
                "evidence": [{"pid": corpus[0]["pid"], "quote": corpus[0]["text"]}],
            }
        ],
    }
    assert audit_questions(rows, corpus, audit, fingerprint, "pdf")["n_literal_answers"] == 1
    with pytest.raises(ValueError):
        audit_questions(rows, corpus, audit, "changed-data", "pdf")
    with pytest.raises(ValueError):
        audit_questions(rows, corpus, audit, fingerprint, "changed-pdf")
    audit["records"][0]["evidence"][0]["quote"] = "Đoạn tự bịa không có trong văn bản"
    with pytest.raises(ValueError, match="trích đoạn"):
        audit_questions(rows, corpus, audit, fingerprint, "pdf")


def test_full_dataset_has_85_unique_questions_and_fifteen_percent_noans():
    from pathlib import Path

    from viqa.common.io import read_json, read_jsonl
    from viqa.data.quyche_qa import questions_fingerprint

    root = Path(__file__).resolve().parents[1]
    rows = read_jsonl(root / "data/manual/quyche_qa_test.jsonl")
    summary = validate_questions(rows)
    # v3 (29/11): 60 câu TV2/TV3 + 25 câu TV1 (qc_q061–085); NoAns 13/85 ≈ 15%.
    assert summary["n_questions"] == 85
    assert summary["n_answerable"] == 72
    assert summary["n_unanswerable"] == 13
    assert summary["authors"] == {"tv1": 25, "tv2": 35, "tv3": 25}
    assert summary["ready_for_benchmark"]
    audit = read_json(root / "results/data/quyche_qa_source_audit.json")
    assert audit["dataset_sha256"] == questions_fingerprint(rows)
    assert {r["qid"] for r in audit["records"]} == {r["qid"] for r in rows}
    snapshot = read_jsonl(root / "data/manual/quyche_qa_smoke25_v1.jsonl")
    assert len(snapshot) == 25
