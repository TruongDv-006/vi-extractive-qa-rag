"""Test bảng chấm tay E6.2 (viqa.evaluation.manual_grading)."""

from __future__ import annotations

import pytest

from viqa.evaluation.manual_grading import (
    GRADING_COLUMNS,
    build_grading_rows,
    read_grading_csv,
    summarize_grading,
    validate_grading_rows,
    write_grading_csv,
)

PID = "quyche:doc:dieu-14:khoan-2"


def _row(qid: str, answerable: str, corr: str, label: str, cite: str) -> dict[str, str]:
    return {
        "qid": qid,
        "answerable": answerable,
        "correctness": corr,
        "label": label,
        "citation_correct": cite,
    }


def test_build_rows_joins_prediction_reference_and_context(tmp_path):
    preds = [
        {
            "qid": "q1",
            "answer": "120 tín chỉ",
            "abstained": False,
            "cited_pids": [PID],
            "retrieved": [{"pid": PID, "score": 1.0, "rank": 1}],
        },
        {"qid": "q2", "answer": "", "abstained": True, "cited_pids": [], "retrieved": []},
    ]
    refs = [
        {
            "qid": "q1",
            "question": "Bao nhiêu?",
            "answer": "120 tín chỉ",
            "answerable": True,
            "article_refs": ["Điều 14, Khoản 2"],
        },
        {"qid": "q2", "question": "Không có?", "answer": "", "answerable": False},
        {"qid": "q3", "question": "Chưa chạy", "answer": "x", "answerable": True},
    ]
    corpus = {PID: {"text": "a" * 20}}
    rows = build_grading_rows(preds, refs, corpus, max_context_chars=10)
    assert [r["qid"] for r in rows] == ["q1", "q2"]  # q3 không có dự đoán thì bỏ qua
    assert rows[0]["retrieved_context"] == "[1] (dieu-14:khoan-2) " + "a" * 10 + " ..."
    assert rows[0]["cited"] == "dieu-14:khoan-2"
    assert rows[1]["answerable"] == "no"
    assert rows[1]["model_answer"] == "[TỪ CHỐI]"

    path = tmp_path / "sheet.csv"
    write_grading_csv(rows, path)
    back = read_grading_csv(path)
    assert list(back[0]) == list(GRADING_COLUMNS)
    assert back[0]["question"] == "Bao nhiêu?"  # BOM utf-8-sig không làm hỏng dấu


def test_summarize_formulas():
    rows = [
        _row("a", "yes", "dung", "dung_co_can_cu", "yes"),
        _row("b", "yes", "mot_phan", "sai_mau_thuan", "no"),
        _row("c", "yes", "tu_choi_sai", "tu_choi_dung", "na"),
        _row("d", "no", "tu_choi_dung", "tu_choi_dung", "na"),
        _row("e", "no", "sai", "sai_bia", "na"),
        _row("f", "yes", "", "", ""),  # chưa chấm
    ]
    s = summarize_grading(rows)
    assert s["n_total"] == 6 and s["n_graded"] == 5
    assert s["accuracy_strict"] == 40.0  # (1 dung + 1 tu_choi_dung) / 5
    assert s["accuracy_lenient"] == 50.0  # thêm 0,5 * 1 mot_phan
    assert s["by_answerable"]["has_ans"]["accuracy_strict"] == pytest.approx(33.33)
    assert s["by_answerable"]["no_ans"]["accuracy_strict"] == 50.0
    # 3 câu không từ chối (a, b, e), 2 câu ảo giác (b, e)
    assert s["hallucination_rate"] == pytest.approx(66.67)
    assert s["hallucination_rate_all"] == 40.0
    assert s["citation_acc"] == 50.0


def test_invalid_labels_are_rejected():
    rows = [_row("a", "yes", "dung", "dung", "yes")]
    assert validate_grading_rows(rows)
    with pytest.raises(ValueError):
        summarize_grading(rows)


def test_empty_sheet_gives_zero_not_division_error():
    s = summarize_grading([_row("a", "yes", "", "", "")])
    assert s["n_graded"] == 0 and s["accuracy_strict"] == 0.0 and s["citation_acc"] == 0.0
