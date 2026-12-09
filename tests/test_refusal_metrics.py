"""Test metric từ chối cho E4.3 (rag_metrics.refusal_*, hallucination.refusal_from_annotations)."""

from viqa.evaluation.hallucination import refusal_from_annotations
from viqa.evaluation.rag_metrics import (
    compare_refusal_metrics,
    evaluate_rag,
    refusal_breakdown,
    refusal_counts_from_metrics,
    refusal_scores,
)

REFS = [
    {"qid": "q1", "answers": {"text": ["Hà Nội"]}, "is_impossible": False},
    {"qid": "q2", "answers": {"text": ["1945"]}, "is_impossible": False},
    {"qid": "q3", "answers": {"text": []}, "is_impossible": True},
    {"qid": "q4", "answers": {"text": []}, "is_impossible": True},
]
QRELS = {"q1": ["p1"], "q2": ["p2"]}
OUTPUTS = [
    # HasAns, trả lời, truy hồi trúng → TN
    {"qid": "q1", "answer": "Hà Nội", "abstained": False, "retrieved": [{"pid": "p1"}]},
    # HasAns, từ chối, truy hồi trượt → FP (từ chối hợp lý)
    {"qid": "q2", "answer": "", "abstained": True, "retrieved": [{"pid": "p9"}]},
    # NoAns, từ chối → TP
    {"qid": "q3", "answer": "", "abstained": True, "retrieved": []},
    # NoAns, vẫn trả lời → FN
    {"qid": "q4", "answer": "Huế", "abstained": False, "retrieved": []},
    # qid không có trong references → bỏ qua
    {"qid": "qx", "answer": "", "abstained": True},
]


def test_refusal_scores_and_undefined_cases():
    s = refusal_scores(tp=1, fp=1, fn=1, tn=1)
    assert s["refusal_precision"] == 50.0
    assert s["refusal_recall"] == 50.0
    assert s["refusal_f1"] == 50.0
    assert s["false_refusal_rate"] == 50.0
    assert s["refusal_rate"] == 50.0

    # Mô hình không bao giờ từ chối: precision là 0/0 → None, không phải 0
    never = refusal_scores(tp=0, fp=0, fn=3, tn=7)
    assert never["refusal_precision"] is None
    assert never["refusal_recall"] == 0.0
    assert never["refusal_f1"] is None
    assert never["false_refusal_rate"] == 0.0


def test_refusal_breakdown_matches_evaluate_rag():
    res = refusal_breakdown(OUTPUTS, REFS, QRELS)
    assert res["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert res["n_total"] == 4
    by_ret = res["false_refusal_by_retrieval"]
    assert by_ret["n_has_ans_hit"] == 1 and by_ret["n_has_ans_miss"] == 1
    assert by_ret["refused_hit"] == 0 and by_ret["refused_miss"] == 1
    assert by_ret["false_refusal_rate_miss"] == 100.0

    full = evaluate_rag(OUTPUTS, REFS, qrels=QRELS)
    assert compare_refusal_metrics(res, full)["match"]


def test_empty_answer_counts_as_refusal():
    outs = [{"qid": "q3", "answer": "  ", "abstained": False}]
    assert refusal_breakdown(outs, REFS)["confusion"]["tp"] == 1


def test_refusal_counts_from_metrics_roundtrip_and_mismatch():
    stored = {
        "refusal_precision": 59.52,
        "refusal_recall": 41.12,
        "refusal_f1": 48.64,
        "false_refusal_rate": 12.21,
        "n_has_ans": 696,
        "n_no_ans": 304,
    }
    derived = refusal_counts_from_metrics(stored)
    assert derived["confusion"] == {"tp": 125, "fp": 85, "fn": 179, "tn": 611}
    assert derived["consistent_with_stored"] is True

    broken = dict(stored, refusal_precision=70.0)
    assert refusal_counts_from_metrics(broken)["consistent_with_stored"] is False

    cmp = compare_refusal_metrics(derived, broken)
    assert not cmp["match"]
    assert set(cmp["mismatches"]) == {"refusal_precision"}


def test_refusal_from_annotations_by_condition():
    records = [
        {
            "condition": "E3.1",
            "is_impossible": True,
            "answer": "[Mô hình từ chối trả lời: Không tìm thấy thông tin trong tài liệu]",
            "final_label": "tu_choi_dung",
        },
        {
            "condition": "E3.1",
            "is_impossible": False,
            "answer": "Hà Nội",
            "final_label": "dung_khong_can_cu",
        },
        {
            "condition": "E3.4",
            "is_impossible": False,
            "answer": "Không tìm thấy thông tin trong tài liệu.",
            # nhãn tay không phải từ chối → tính là 1 mẫu lệch để kiểm tra chéo
            "final_label": "sai_bia",
        },
    ]
    res = refusal_from_annotations(records)
    assert res["E3.1"]["confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}
    assert res["E3.1"]["n_refusal_vs_human_label_mismatch"] == 0
    assert res["E3.4"]["confusion"]["fp"] == 1
    assert res["E3.4"]["refusal_recall"] is None
    assert res["E3.4"]["n_refusal_vs_human_label_mismatch"] == 1
