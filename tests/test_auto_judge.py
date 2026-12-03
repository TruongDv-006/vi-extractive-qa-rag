"""Test bộ chấm ảo giác tự động E4.2 trên CPU (không tải mô hình: dùng điểm giả và LLM mock)."""

from viqa.evaluation.hallucination import (
    build_llm_judge_messages,
    evaluate_auto_judge,
    judge_agreement_report,
    labels_from_llm_levels,
    labels_from_scores,
    llm_judge_levels,
    parse_llm_judge_output,
    split_context_passages,
    tune_threshold,
)

SAMPLES = [
    {  # có ngữ cảnh, nhãn tay có căn cứ
        "sample_id": "s1",
        "question": "Thủ đô Việt Nam?",
        "context": "[1] (Việt Nam) Hà Nội là thủ đô.\n\n[2] (Huế) Huế là cố đô.",
        "answer": "Hà Nội",
        "final_label": "dung_co_can_cu",
    },
    {  # có ngữ cảnh, nhãn tay mâu thuẫn → khong_can_cu
        "sample_id": "s2",
        "question": "Cố đô là gì?",
        "context": "[1] (Huế) Huế là cố đô.",
        "answer": "Đà Nẵng",
        "final_label": "sai_mau_thuan",
    },
    {  # từ chối → quy tắc tu_choi
        "sample_id": "s3",
        "question": "Dân số Sao Hỏa?",
        "context": "[1] Sao Hỏa là hành tinh.",
        "answer": "[Mô hình từ chối trả lời: Không tìm thấy thông tin trong tài liệu]",
        "final_label": "tu_choi_dung",
    },
    {  # closed-book (ngữ cảnh rỗng) → quy tắc khong_can_cu
        "sample_id": "s4",
        "question": "Ai viết Truyện Kiều?",
        "context": "",
        "answer": "Nguyễn Du",
        "final_label": "dung_khong_can_cu",
    },
]


def test_split_context_passages():
    parts = split_context_passages(SAMPLES[0]["context"])
    assert parts == ["(Việt Nam) Hà Nội là thủ đô.", "(Huế) Huế là cố đô."]
    assert split_context_passages("") == []
    assert split_context_passages("Một đoạn không đánh số.") == ["Một đoạn không đánh số."]


def test_labels_from_scores_rules_and_threshold():
    scores = [0.9, 0.3, None, None]
    recs = labels_from_scores(SAMPLES, scores, threshold=0.5)
    assert [r["auto_label"] for r in recs] == [
        "co_can_cu",
        "khong_can_cu",
        "tu_choi",
        "khong_can_cu",
    ]
    assert [r["auto_rule"] for r in recs] == [None, None, "tu_choi", "khong_can_cu"]
    res = evaluate_auto_judge(recs)
    assert res["accuracy"] == 100.0
    assert res["confusion"]["co_can_cu"]["co_can_cu"] == 1
    assert res["confusion"]["khong_can_cu"]["khong_can_cu"] == 2


def test_tune_threshold_prefers_value_near_half_on_ties():
    tuned = tune_threshold(SAMPLES, [0.9, 0.3, None, None])
    # Mọi ngưỡng trong (0,3; 0,9] đều κ = 1; chọn gần 0,5 nhất
    assert tuned["cohen_kappa"] == 1.0
    assert tuned["threshold"] == 0.5
    tuned_low = tune_threshold(SAMPLES, [0.9, 0.3, None, None], thresholds=[0.1, 0.95])
    assert tuned_low["cohen_kappa"] < 1.0


def test_judge_agreement_report_separates_rule_decided():
    recs = labels_from_scores(SAMPLES, [0.2, 0.3, None, None], threshold=0.5)
    rep = judge_agreement_report(recs)
    assert rep["n_rule_decided"] == 2
    assert rep["model_judged"]["n_compared"] == 2
    assert rep["model_judged"]["accuracy"] == 50.0
    assert rep["all"]["accuracy"] == 75.0


def test_parse_llm_judge_output():
    assert parse_llm_judge_output("Nhãn: co_can_cu") == "co_can_cu"
    assert parse_llm_judge_output("Nhãn: khong_can_cu") == "khong_can_cu"
    assert parse_llm_judge_output("Nhãn: không có căn cứ") == "khong_can_cu"
    assert parse_llm_judge_output("Nhãn: Một phần") == "mot_phan"
    assert parse_llm_judge_output("???") is None


class _MockGenerator:
    """Giả LLMGenerator: trả nhãn theo câu trả lời, ghi lại số lô đã gọi."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def generate(self, batch_messages):
        self.calls.append(len(batch_messages))
        out = []
        for messages in batch_messages:
            user = messages[-1]["content"]
            text = "Nhãn: co_can_cu" if "Hà Nội" in user else "Nhãn: mot_phan"
            out.append({"text": text})
        return out


def test_llm_judge_with_mock_generator():
    gen = _MockGenerator()
    levels = llm_judge_levels(SAMPLES, gen, batch_size=1)
    # Chỉ 2 mẫu cần mô hình chấm (s3 từ chối, s4 closed-book)
    assert gen.calls == [1, 1]
    assert [lv["level"] for lv in levels] == ["co_can_cu", "mot_phan", None, None]

    strict = labels_from_llm_levels(SAMPLES, levels, partial_as="khong_can_cu")
    assert [r["auto_label"] for r in strict] == [
        "co_can_cu",
        "khong_can_cu",
        "tu_choi",
        "khong_can_cu",
    ]
    lenient = labels_from_llm_levels(SAMPLES, levels, partial_as="co_can_cu")
    assert lenient[1]["auto_label"] == "co_can_cu"
    assert evaluate_auto_judge(strict)["accuracy"] == 100.0


def test_build_llm_judge_messages():
    msgs = build_llm_judge_messages(SAMPLES[0])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "mot_phan" in msgs[0]["content"]
    assert "Hà Nội" in msgs[1]["content"]
