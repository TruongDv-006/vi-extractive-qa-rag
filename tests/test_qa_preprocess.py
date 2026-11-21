"""Test cho viqa.qa.preprocess (T1-TV1-05). Ví dụ tiếng Việt do nhóm tự soạn."""

from __future__ import annotations

from itertools import pairwise

import pytest

from viqa.qa.preprocess import (
    CLS_INDEX,
    check_window_params,
    prepare_eval_features,
    prepare_train_features,
    token_span_to_text,
    window_starts,
)

SMALL = {"max_length": 64, "doc_stride": 16, "max_question_tokens": 16}

MODEL_NAME = "FacebookAI/xlm-roberta-base"


@pytest.fixture(scope="module")
def tokenizer():
    """Nạp fast tokenizer của XLM-R (chỉ tokenizer). Không tải được (offline) thì bỏ qua."""
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
    except Exception as exc:  # noqa: BLE001 - lỗi mạng có nhiều kiểu
        pytest.skip(f"Không tải được tokenizer {MODEL_NAME}: {exc}")


def make_example(qid: str, question: str, context: str, answer: str | None) -> dict:
    """Tạo bản ghi theo schema docs/03 §3.1 (chỉ các trường preprocess cần)."""
    if answer is None:
        answers = {"text": [], "answer_start": []}
    else:
        start = context.index(answer)
        answers = {"text": [answer], "answer_start": [start]}
    return {
        "qid": qid,
        "question": question,
        "context": context,
        "answers": answers,
        "is_impossible": answer is None,
    }


SHORT_CONTEXT = (
    "Hà Nội là thủ đô của nước Cộng hòa Xã hội chủ nghĩa Việt Nam. "
    "Thành phố có diện tích khoảng 3.359 km² và dân số hơn 8 triệu người (năm 2019)."
)

# Ngữ cảnh dài: 30 câu đánh số, đáp án nằm ở câu gần cuối.
LONG_CONTEXT = " ".join(
    f"Câu thứ {i} nói về lịch sử của vùng đất phương Nam qua nhiều thời kỳ." for i in range(30)
) + " Người sáng lập thư viện là ông Nguyễn Văn Bình."


def test_answer_in_window_round_trip(tokenizer):
    """Đáp án nằm trong cửa sổ: nhãn token suy ngược ra ký tự phải đúng đáp án."""
    cases = [
        ("Thủ đô của Việt Nam là thành phố nào?", "Hà Nội"),
        ("Diện tích của Hà Nội là bao nhiêu?", "khoảng 3.359 km²"),
        ("Dân số Hà Nội năm 2019 là bao nhiêu?", "hơn 8 triệu người"),
        ("Hà Nội là thủ đô của nước nào?", "Cộng hòa Xã hội chủ nghĩa Việt Nam"),
    ]
    examples = [make_example(f"q{i}", q, SHORT_CONTEXT, a) for i, (q, a) in enumerate(cases)]
    train = prepare_train_features(examples, tokenizer)
    evals = prepare_eval_features(examples, tokenizer)
    assert len(train["input_ids"]) == len(examples)  # đoạn ngắn: mỗi câu hỏi một feature
    for i, (_, answer) in enumerate(cases):
        s, e = train["start_positions"][i], train["end_positions"][i]
        assert s != CLS_INDEX and s <= e
        assert token_span_to_text(SHORT_CONTEXT, evals["offset_mapping"][i], s, e) == answer


def test_no_answer_labels_cls(tokenizer):
    """Câu không có đáp án (kể cả answers = None như split test của mirror) → nhãn CLS."""
    ex1 = make_example("q_null", "Hà Nội có bao nhiêu sân bay quốc tế?", SHORT_CONTEXT, None)
    ex2 = {**ex1, "qid": "q_none", "answers": None, "is_impossible": False}
    train = prepare_train_features([ex1, ex2], tokenizer)
    assert train["start_positions"] == [CLS_INDEX, CLS_INDEX]
    assert train["end_positions"] == [CLS_INDEX, CLS_INDEX]


def test_impossible_ignores_plausible_answer(tokenizer):
    """is_impossible = true thì vẫn là CLS dù bản ghi có plausible_answers."""
    ex = make_example("q", "Thủ đô của Lào là gì?", SHORT_CONTEXT, None)
    ex["plausible_answers"] = {"text": ["Hà Nội"], "answer_start": [0]}
    train = prepare_train_features([ex], tokenizer)
    assert (train["start_positions"][0], train["end_positions"][0]) == (CLS_INDEX, CLS_INDEX)


def test_long_context_sliding_window(tokenizer):
    """Đoạn dài với max_length nhỏ: nhiều feature; cửa sổ chứa trọn đáp án mới có nhãn thật."""
    answer = "ông Nguyễn Văn Bình"
    ex = make_example("q_long", "Ai là người sáng lập thư viện?", LONG_CONTEXT, answer)
    train = prepare_train_features([ex], tokenizer, **SMALL)
    evals = prepare_eval_features([ex], tokenizer, **SMALL)

    n_features = len(train["input_ids"])
    assert n_features > 5
    assert len(evals["input_ids"]) == n_features
    assert set(train["example_index"]) == {0}
    assert all(len(ids) == 64 for ids in train["input_ids"])  # padding="max_length"

    labeled = [i for i in range(n_features) if train["start_positions"][i] != CLS_INDEX]
    assert labeled, "phải có ít nhất một cửa sổ chứa trọn đáp án"
    assert len(labeled) < n_features  # các cửa sổ đầu không chứa đáp án → CLS
    for i in labeled:
        s, e = train["start_positions"][i], train["end_positions"][i]
        assert token_span_to_text(LONG_CONTEXT, evals["offset_mapping"][i], s, e) == answer
    # Cửa sổ có nhãn CLS thì thật sự không chứa trọn đáp án.
    start_char = LONG_CONTEXT.index(answer)
    end_char = start_char + len(answer)
    for i in set(range(n_features)) - set(labeled):
        ctx = [off for off in evals["offset_mapping"][i] if off is not None]
        assert not (ctx[0][0] <= start_char and ctx[-1][1] >= end_char)


def test_answer_cut_by_window_boundary_is_cls(tokenizer):
    """Đáp án bị biên cửa sổ cắt ngang (không nằm trọn) thì cửa sổ đó gán CLS."""
    answer = "lịch sử của vùng đất phương Nam qua nhiều thời kỳ"
    context = LONG_CONTEXT
    start_char = context.index("Câu thứ 5 nói về ") + len("Câu thứ 5 nói về ")
    ex = {
        "qid": "q_cut",
        "question": "Câu thứ 5 nói về điều gì?",
        "context": context,
        "answers": {"text": [answer], "answer_start": [start_char]},
        "is_impossible": False,
    }
    train = prepare_train_features([ex], tokenizer, **SMALL)
    evals = prepare_eval_features([ex], tokenizer, **SMALL)
    end_char = start_char + len(answer)
    for i in range(len(train["input_ids"])):
        ctx = [off for off in evals["offset_mapping"][i] if off is not None]
        contains = ctx[0][0] <= start_char and ctx[-1][1] >= end_char
        is_cls = train["start_positions"][i] == CLS_INDEX
        assert contains != is_cls


def test_eval_offsets_none_outside_context(tokenizer):
    """Eval feature: offset của câu hỏi, token đặc biệt, padding là None; giữ example_id."""
    ex = make_example("q_eval", "Thủ đô của Việt Nam là thành phố nào?", SHORT_CONTEXT, "Hà Nội")
    evals = prepare_eval_features([ex], tokenizer, max_length=128, doc_stride=32)
    assert evals["example_id"] == ["q_eval"]
    offsets = evals["offset_mapping"][0]
    assert offsets[CLS_INDEX] is None  # <s>
    first_ctx = next(k for k, off in enumerate(offsets) if off is not None)
    assert first_ctx > 3  # trước đó là các token của câu hỏi và </s></s>
    assert offsets[-1] is None  # padding
    assert all(off is None or SHORT_CONTEXT[off[0] : off[1]] for off in offsets)


def test_question_truncation_and_strip(tokenizer):
    """Câu hỏi bỏ khoảng trắng đầu; câu hỏi quá dài bị cắt còn max_question_tokens token."""
    ex = make_example("q", "   Thủ đô của Việt Nam là thành phố nào?", SHORT_CONTEXT, "Hà Nội")
    stripped = {**ex, "question": ex["question"].lstrip()}
    a = prepare_train_features([ex], tokenizer)
    b = prepare_train_features([stripped], tokenizer)
    assert a == b

    long_q = "Tại sao " + "rất " * 100 + "nhiều người thích Hà Nội?"
    ex_long = make_example("q_long", long_q, SHORT_CONTEXT, "Hà Nội")
    evals = prepare_eval_features([ex_long], tokenizer, max_length=128, doc_stride=16,
                                  max_question_tokens=16)
    first_ctx = next(k for k, off in enumerate(evals["offset_mapping"][0]) if off is not None)
    assert first_ctx == 1 + 16 + 2  # <s> + 16 token câu hỏi + </s></s>
    train = prepare_train_features([ex_long], tokenizer, max_length=128, doc_stride=16,
                                   max_question_tokens=16)
    s, e = train["start_positions"][0], train["end_positions"][0]
    assert token_span_to_text(SHORT_CONTEXT, evals["offset_mapping"][0], s, e) == "Hà Nội"


def test_window_starts():
    """Bước nhảy = budget - doc_stride; cửa sổ cuối phủ tới hết ngữ cảnh."""
    assert window_starts(10, budget=4, doc_stride=1) == [0, 3, 6]
    assert window_starts(4, budget=4, doc_stride=1) == [0]
    assert window_starts(0, budget=4, doc_stride=1) == [0]
    for n in range(1, 50):
        starts = window_starts(n, budget=7, doc_stride=3)
        assert starts[-1] + 7 >= n  # phủ hết
        assert all(b - a == 4 for a, b in pairwise(starts))


def test_single_window_matches_library(tokenizer):
    """Khi không phải chia cửa sổ, input_ids phải giống hệt tokenizer của thư viện."""
    q = "Thủ đô của Việt Nam là thành phố nào?"
    ex = make_example("q", q, SHORT_CONTEXT, "Hà Nội")
    ours = prepare_eval_features([ex], tokenizer, max_length=128, doc_stride=32)
    lib = tokenizer(q, SHORT_CONTEXT, max_length=128, padding="max_length", truncation=True)
    assert ours["input_ids"][0] == lib["input_ids"]
    assert ours["attention_mask"][0] == lib["attention_mask"]


def test_long_context_covers_whole_context(tokenizer):
    """Ngữ cảnh dài: hợp các cửa sổ phủ toàn bộ token ngữ cảnh (không mất đoạn cuối)."""
    ex = make_example("q", "Ai là người sáng lập thư viện?", LONG_CONTEXT, "ông Nguyễn Văn Bình")
    evals = prepare_eval_features([ex], tokenizer, **SMALL)
    covered = {off for offs in evals["offset_mapping"] for off in offs if off is not None}
    all_offsets = tokenizer(LONG_CONTEXT, add_special_tokens=False, return_offsets_mapping=True)
    assert covered == {tuple(o) for o in all_offsets["offset_mapping"]}


def test_invalid_doc_stride_raises(tokenizer):
    """doc_stride quá lớn so với chỗ còn lại cho ngữ cảnh → ValueError rõ ràng."""
    check_window_params(tokenizer, max_length=384, doc_stride=128, max_question_tokens=64)
    with pytest.raises(ValueError, match="doc_stride"):
        check_window_params(tokenizer, max_length=64, doc_stride=60, max_question_tokens=16)
    with pytest.raises(ValueError, match="max_length"):
        check_window_params(tokenizer, max_length=16, doc_stride=0, max_question_tokens=16)
