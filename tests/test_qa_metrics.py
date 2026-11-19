"""Test cho viqa.evaluation.qa_metrics (T1-TV1-06). Ví dụ do nhóm tự soạn, kết quả tính tay."""

import unicodedata

import pytest

from viqa.evaluation.qa_metrics import (
    evaluate,
    exact_match,
    f1_score,
    find_best_threshold,
    normalize_answer,
)


def _ref(qid: str, answers: list[str]) -> dict:
    """Tạo bản ghi tối giản theo schema 3.1 (chỉ các trường metric cần)."""
    return {
        "qid": qid,
        "answers": {"text": answers, "answer_start": [0] * len(answers)},
        "is_impossible": not answers,
    }


# ---------- Chuẩn hóa ----------


def test_punctuation_and_case():
    assert normalize_answer("  Hà   Nội, ") == "hà nội"
    assert normalize_answer("“Truyện Kiều”…") == "truyện kiều"
    assert exact_match("hà nội,", ["Hà Nội"]) == 1.0


def test_keeps_vietnamese_diacritics():
    # Không được bỏ dấu: "Hà" và "Ha" là khác nhau.
    assert exact_match("Ha Noi", ["Hà Nội"]) == 0.0


def test_nfc_vs_nfd():
    nfd = unicodedata.normalize("NFD", "Hà Nội")
    assert nfd != "Hà Nội"
    assert exact_match(nfd, ["Hà Nội"]) == 1.0


@pytest.mark.parametrize(
    "new_style, old_style",
    [("hoà bình", "Hòa Bình"), ("thuỷ điện", "thủy điện"), ("khoẻ", "khỏe"), ("HOÀ", "hòa")],
)
def test_tone_position_old_vs_new(new_style, old_style):
    assert normalize_answer(new_style) == normalize_answer(old_style)


def test_tone_cases_unchanged():
    # "quý": u thuộc phụ âm "qu" nên dấu luôn trên y; "hoàng" có phụ âm cuối.
    assert normalize_answer("quý") == "quý"
    assert normalize_answer("hoàng") == "hoàng"


def test_hidden_chars_removed():
    assert normalize_answer("Hà​Nội") == normalize_answer("HàNội")


# ---------- EM / F1 ----------


def test_partial_f1_from_docs():
    # docs/04 §2.1: P = 2/4, R = 2/2 → F1 = 2/3.
    assert f1_score("thủ đô Hà Nội", ["Hà Nội"]) == pytest.approx(2 / 3)
    assert exact_match("thủ đô Hà Nội", ["Hà Nội"]) == 0.0


def test_partial_f1_other():
    # P = 2/3, R = 2/2 → F1 = 0,8.
    assert f1_score("sông Hồng chảy", ["sông Hồng"]) == pytest.approx(0.8)
    assert f1_score("Đà Nẵng", ["Hà Nội"]) == 0.0


def test_multiple_golds_take_max():
    golds = ["năm 1945", "1945"]
    assert exact_match("1945", golds) == 1.0
    assert f1_score("tháng 9 năm 1945", golds) == pytest.approx(2 * 0.5 * 1 / 1.5)


def test_no_answer_question():
    assert exact_match("", [""]) == 1.0
    assert f1_score("", [""]) == 1.0
    assert exact_match("Hà Nội", [""]) == 0.0
    assert f1_score("Hà Nội", [""]) == 0.0
    # Dự đoán chỉ gồm dấu câu coi như rỗng.
    assert f1_score(" . ", [""]) == 1.0


# ---------- evaluate ----------


def test_evaluate_aggregates_hasans_noans():
    refs = [_ref("q1", ["Hà Nội"]), _ref("q2", ["sông Hồng"]), _ref("q3", [])]
    preds = {"q1": "Hà Nội", "q2": "sông Hồng chảy", "q3": ""}
    m = evaluate(preds, refs)
    assert m["total"] == 3
    assert m["exact"] == pytest.approx(66.67)  # (1 + 0 + 1) / 3
    assert m["f1"] == pytest.approx(93.33)  # (1 + 0,8 + 1) / 3
    assert (m["HasAns_total"], m["NoAns_total"]) == (2, 1)
    assert m["HasAns_exact"] == 50.0
    assert m["HasAns_f1"] == 90.0
    assert m["NoAns_exact"] == 100.0
    assert "best_f1" not in m


def test_evaluate_accepts_list_predictions():
    refs = [_ref("q1", ["Hà Nội"])]
    m = evaluate([{"qid": "q1", "text": "hà nội."}], refs)
    assert m["exact"] == 100.0


def test_missing_prediction_counts_as_empty():
    refs = [_ref("q1", ["Hà Nội"]), _ref("q2", [])]
    with pytest.warns(UserWarning):
        m = evaluate({"q1": "Hà Nội"}, refs)
    assert m["exact"] == 100.0  # q2 thiếu → rỗng → đúng vì không có đáp án


# ---------- Ngưỡng null ----------


def _threshold_case():
    refs = [_ref("q1", ["Hà Nội"]), _ref("q2", ["Huế"]), _ref("q3", []), _ref("q4", [])]
    preds = {"q1": "Hà Nội", "q2": "Đà Nẵng", "q3": "abc", "q4": "xyz"}
    null_odds = {"q1": -2.0, "q2": 1.0, "q3": 3.0, "q4": -1.0}
    return refs, preds, null_odds


def test_find_best_threshold_by_hand():
    # Bắt đầu: mọi câu rỗng → đúng 2 câu NoAns (q3, q4), điểm = 2.
    # Mở theo null_odds tăng dần: q1(-2) +1 → 3 (kỷ lục, τ=-2); q4(-1) −1 → 2;
    # q2(1) +0 → 2; q3(3) −1 → 1. Tốt nhất 3/4 = 75 với τ = -2.
    refs, preds, null_odds = _threshold_case()
    scores = {"q1": 1.0, "q2": 0.0, "q3": 0.0, "q4": 0.0}
    has_ans = {"q1": True, "q2": True, "q3": False, "q4": False}
    best, thresh = find_best_threshold(null_odds, scores, has_ans, preds)
    assert best == pytest.approx(75.0)
    assert thresh == -2.0


def test_evaluate_with_null_odds():
    refs, preds, null_odds = _threshold_case()
    m = evaluate(preds, refs, null_odds)
    assert m["exact"] == 25.0  # chưa áp ngưỡng: chỉ q1 đúng
    assert m["best_exact"] == 75.0
    assert m["best_exact_thresh"] == -2.0
    assert m["best_f1"] == 75.0
    assert m["best_f1_thresh"] == -2.0


def test_threshold_all_null_is_best():
    # Mọi dự đoán đều sai → tốt nhất là trả rỗng hết; τ phải nhỏ hơn mọi null_odds.
    refs = [_ref("q1", ["Huế"]), _ref("q2", [])]
    null_odds = {"q1": 0.5, "q2": 0.7}
    m = evaluate({"q1": "Đà Nẵng", "q2": "abc"}, refs, null_odds)
    assert m["best_exact"] == 50.0
    assert all(odds > m["best_exact_thresh"] for odds in null_odds.values())


def test_threshold_all_null_with_negative_odds():
    # null_odds âm: τ = 0 (như script SQuAD gốc) sẽ vẫn trả lời cả hai câu, được 0 điểm thay
    # vì 50. τ trả về phải thực sự làm mọi câu rỗng, tức nhỏ hơn mọi null_odds.
    null_odds = {"q1": -3.0, "q2": -1.0}
    best, thresh = find_best_threshold(
        null_odds, {"q1": 0.0, "q2": 0.0}, {"q1": True, "q2": False},
        {"q1": "Đà Nẵng", "q2": "abc"},
    )
    assert best == pytest.approx(50.0)
    assert thresh < min(null_odds.values())
