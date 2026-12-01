"""Test cho viqa.evaluation.error_analysis (dữ liệu tự soạn, chạy CPU)."""

from __future__ import annotations

import pytest

from viqa.evaluation.error_analysis import (
    analyze,
    breakdown,
    bucket_label,
    bucket_order,
    bucketize,
    context_snippet,
    outcome_of,
    qa_confusion,
    question_type,
    select_failures,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Ai là người sáng lập ra nhà Lý?", "PERSON"),
        # "ai" nằm trong "hai", "lại", "mai" không được tính là PERSON.
        ("Hai bên đã ký hiệp ước gì?", "WHAT"),
        ("Trận chiến diễn ra lại vào năm nào?", "TIME"),
        ("Ngày mai sẽ có mấy chuyến bay?", "NUMBER"),
        ("Tại sao Paris trở thành trung tâm văn hóa?", "WHY"),
        ("Vì sao quân Pháp rút lui?", "WHY"),
        ("Thành phố phát triển như thế nào?", "HOW"),  # không bị "nào" kéo về WHAT
        ("Kinh đô được dời đi ở đâu?", "LOCATION"),
        ("Dân số của Hà Nội là bao nhiêu?", "NUMBER"),
        ("Ông sinh năm bao nhiêu?", "TIME"),  # năm bao nhiêu = thời điểm
        ("Cuộc chiến kéo dài bao nhiêu năm?", "NUMBER"),  # bao nhiêu năm = khoảng thời gian
        ("Khi nào nhà Nguyễn được thành lập?", "TIME"),
        ("Sông Hồng chảy qua tỉnh nào?", "WHAT"),
        ("Nêu tên thủ đô của Pháp.", "OTHER"),
        ("Ai đã làm điều đó và tại sao?", "WHY"),  # nhiều từ để hỏi: theo thứ tự ưu tiên
    ],
)
def test_question_type(question: str, expected: str) -> None:
    assert question_type(question) == expected


def test_question_type_normalizes_case_and_tone() -> None:
    # Viết hoa và dấu thanh kiểu mới vẫn nhận đúng (đi qua normalize_answer).
    assert question_type("TẠI SAO lại như vậy") == "WHY"
    assert question_type("Ở ĐÂU?") == "LOCATION"


def test_bucket_label_boundaries() -> None:
    edges = (2, 4)
    assert bucketize([0, 1, 2, 3, 4, 100], edges) == [
        "<2", "<2", "[2, 4)", "[2, 4)", "≥4", "≥4"]
    assert bucket_order(edges) == ["<2", "[2, 4)", "≥4"]
    with pytest.raises(ValueError):
        bucket_label(1, (4, 2))
    with pytest.raises(ValueError):
        bucket_label(1, ())


@pytest.mark.parametrize(
    ("has_ans", "pred", "exact", "f1", "expected"),
    [
        (True, "Hà Nội", 1.0, 1.0, "exact"),
        (True, "thủ đô Hà Nội", 0.0, 0.67, "partial"),
        (True, "Huế", 0.0, 0.0, "wrong_span"),
        (True, "", 0.0, 0.0, "false_empty"),
        (True, " . ", 0.0, 0.0, "false_empty"),  # chỉ có dấu câu = rỗng sau chuẩn hóa
        (False, "Huế", 0.0, 0.0, "hallucinated"),
        (False, "", 1.0, 1.0, "correct_empty"),
    ],
)
def test_outcome_of(has_ans, pred, exact, f1, expected) -> None:
    assert outcome_of(has_ans, pred, exact, f1) == expected


def _ref(qid: str, question: str, answer: str | None, context: str = "") -> dict:
    context = context or f"Văn bản mẫu có chứa {answer or 'gì đó'} ở giữa."
    if answer is None:
        return {"qid": qid, "question": question, "context": context, "is_impossible": True,
                "answers": {"text": [], "answer_start": []}}
    return {"qid": qid, "question": question, "context": context, "is_impossible": False,
            "answers": {"text": [answer], "answer_start": [context.find(answer)]}}


REFS = [
    _ref("q1", "Ai là vua?", "Lý Thái Tổ"),        # exact
    _ref("q2", "Năm nào dời đô?", "năm 1010"),      # partial
    _ref("q3", "Ở đâu?", "Thăng Long"),             # wrong_span
    _ref("q4", "Bao nhiêu người?", "ba người"),     # false_empty
    _ref("q5", "Vì sao?", None),                    # hallucinated
    _ref("q6", "Như thế nào?", None),               # correct_empty
]
PREDS = {"q1": "Lý Thái Tổ", "q2": "1010", "q3": "Hoa Lư", "q4": "", "q5": "vì mưa",
         "q6": ""}


def test_analyze_confusion_and_breakdowns() -> None:
    summary, rows = analyze(PREDS, REFS, answer_edges=(2, 3), context_edges=(5,))
    assert [r["outcome"] for r in rows] == [
        "exact", "partial", "wrong_span", "false_empty", "hallucinated", "correct_empty"]
    conf = summary["confusion"]
    assert conf["matrix"] == {"HasAns": {"answer": 3, "empty": 1},
                              "NoAns": {"answer": 1, "empty": 1}}
    # Trả rỗng 2 lần, đúng 1 → precision 50; NoAns có 2 câu, bắt được 1 → recall 50.
    assert conf["empty_precision"] == 50.0 and conf["empty_recall"] == 50.0
    assert summary["n_has_ans"] == 4 and summary["n_no_ans"] == 2
    # EM tổng: q1 và q6 đúng → 2/6.
    assert summary["exact"] == pytest.approx(33.33)
    # Độ dài đáp án chỉ tính HasAns: "Lý Thái Tổ" = 3 âm tiết → "≥3"; còn lại 2 âm tiết.
    by_len = {g["group"]: g["n"] for g in summary["by_answer_length"]}
    assert by_len == {"[2, 3)": 3, "≥3": 1}
    by_type = [g["group"] for g in summary["by_question_type"]]
    assert by_type == ["WHY", "HOW", "TIME", "NUMBER", "LOCATION", "PERSON"]  # đúng thứ tự
    # Summary không được chứa văn bản gốc (sẽ commit vào results/).
    assert "Lý Thái Tổ" not in str(summary)


def test_breakdown_shares_and_counts() -> None:
    rows = [{"t": "a", "exact": 1.0, "f1": 1.0, "has_ans": True},
            {"t": "a", "exact": 0.0, "f1": 0.5, "has_ans": False},
            {"t": "b", "exact": 0.0, "f1": 0.0, "has_ans": True}]
    table = breakdown(rows, "t", order=["b", "a"])
    assert [g["group"] for g in table] == ["b", "a"]
    a = table[1]
    assert (a["n"], a["share"], a["exact"], a["f1"], a["n_no_ans"]) == (2, 66.67, 50.0, 75.0, 1)


def test_qa_confusion_empty_input() -> None:
    conf = qa_confusion([])
    assert conf["empty_precision"] == 0.0 and conf["outcomes"]["exact"]["pct"] == 0.0


def test_select_failures_round_robin_and_deterministic() -> None:
    _, rows = analyze(PREDS, REFS)
    chosen = select_failures(rows, n=10, seed=1)
    # Chỉ có 4 lỗi (exact và correct_empty không phải lỗi), mỗi loại đúng một.
    assert sorted(r["outcome"] for r in chosen) == [
        "false_empty", "hallucinated", "partial", "wrong_span"]
    assert [r["qid"] for r in select_failures(rows, n=2, seed=1)] == [
        r["qid"] for r in select_failures(rows, n=2, seed=1)]


def test_context_snippet() -> None:
    ctx = "a" * 300 + "ĐÁP ÁN" + "b" * 300
    snip = context_snippet(ctx, "ĐÁP ÁN", width=10)
    assert snip == "…" + "a" * 10 + "ĐÁP ÁN" + "b" * 10 + "…"
    assert context_snippet("ngắn", "không có") == "ngắn"
