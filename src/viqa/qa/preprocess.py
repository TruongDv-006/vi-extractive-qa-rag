"""Tiền xử lý Extractive QA cho XLM-R (fast tokenizer có `offset_mapping`).

Task: T1-TV1-05 (TV1). Đặc tả: docs/modules/03-extractive-qa.md §5.1.

Ý tưởng chính
-------------
1. Ghép cặp (câu hỏi, ngữ cảnh) thành `<s> câu hỏi </s></s> ngữ cảnh </s>` (định dạng RoBERTa).
2. Ngữ cảnh dài hơn chỗ trống trong `max_length` được chia thành nhiều **cửa sổ trượt**
   (feature). Hai cửa sổ liền nhau chồng lấn `doc_stride` token, để đáp án nằm gần biên cửa sổ
   này vẫn nằm trọn trong cửa sổ kế tiếp. Chỉ ngữ cảnh bị chia, câu hỏi được lặp lại ở mọi cửa sổ.
3. Nhãn huấn luyện là cặp (start, end) theo chỉ số token. Nếu câu hỏi không có đáp án, hoặc đáp
   án không nằm **trọn** trong cửa sổ, nhãn là (0, 0), tức token `<s>` (CLS). Nhờ vậy mô hình học
   được "null score" = logit_start[CLS] + logit_end[CLS].
4. Khi đánh giá: giữ `example_id` và `offset_mapping` (đặt `None` cho token không thuộc ngữ
   cảnh) để hậu xử lý ánh xạ span token ngược về đoạn ký tự trong ngữ cảnh gốc.

Vì sao tự chia cửa sổ thay vì dùng `return_overflowing_tokens=True` của tokenizer?
    Với `tokenizers` 0.23 (transformers 5.x), cặp (câu hỏi, ngữ cảnh) chỉ trả về **một** phần
    overflow, nên đoạn dài bị mất phần sau mà không báo lỗi. Tự chia cửa sổ trên token ngữ cảnh
    cho kết quả giống nhau ở mọi phiên bản thư viện và dễ kiểm thử. Tokenizer chỉ được dùng để
    tách subword và lấy offset; offset của ngữ cảnh tokenize riêng trùng với offset trong cặp.

Đầu vào là list bản ghi theo schema docs/03 §3.1. Đầu ra là dict cột (`dict[str, list]`), có thể
đổi sang HF `Dataset` bằng `datasets.Dataset.from_dict(...)` khi cần dùng với `Trainer`.
"""

from __future__ import annotations

from typing import Any

CLS_INDEX = 0  # Vị trí token <s> (CLS) trong mọi feature, dùng làm nhãn cho câu không có đáp án.


def context_budget(tokenizer: Any, max_length: int, n_question_tokens: int) -> int:
    """Số token ngữ cảnh tối đa trong một cửa sổ = max_length - câu hỏi - token đặc biệt."""
    return max_length - n_question_tokens - tokenizer.num_special_tokens_to_add(pair=True)


def check_window_params(
    tokenizer: Any, max_length: int, doc_stride: int, max_question_tokens: int
) -> None:
    """Kiểm tra tham số cửa sổ, báo lỗi rõ ràng trước khi xử lý.

    Trường hợp xấu nhất (câu hỏi dài đúng `max_question_tokens`), chỗ cho ngữ cảnh là
        budget = max_length - max_question_tokens - số token đặc biệt (4 với XLM-R).
    Phần chồng lấn `doc_stride` phải nhỏ hơn budget, nếu không cửa sổ sẽ không tiến lên được.
    """
    budget = context_budget(tokenizer, max_length, max_question_tokens)
    if budget <= 0:
        raise ValueError(
            f"max_length={max_length} quá nhỏ: không còn chỗ cho ngữ cảnh "
            f"(max_question_tokens={max_question_tokens})."
        )
    if not 0 <= doc_stride < budget:
        raise ValueError(
            f"doc_stride={doc_stride} phải thuộc [0, {budget}), tức nhỏ hơn max_length - "
            "max_question_tokens - số token đặc biệt, để cửa sổ trượt tiến lên được."
        )


def window_starts(n_context_tokens: int, budget: int, doc_stride: int) -> list[int]:
    """Vị trí bắt đầu (theo token ngữ cảnh) của từng cửa sổ.

    Mỗi cửa sổ dài tối đa `budget` token; cửa sổ sau bắt đầu sớm hơn điểm kết thúc của cửa sổ
    trước `doc_stride` token, tức bước nhảy = budget - doc_stride. Ngữ cảnh rỗng vẫn có 1 cửa sổ.
    Ví dụ n=10, budget=4, stride=1: các cửa sổ [0,4) [3,7) [6,10).
    """
    starts = [0]
    while starts[-1] + budget < n_context_tokens:
        starts.append(starts[-1] + budget - doc_stride)
    return starts


def build_pair_ids(tokenizer: Any, q_ids: list[int], c_ids: list[int]) -> tuple[list[int], int]:
    """Ghép cặp theo định dạng RoBERTa/XLM-R: `<s> q </s></s> c </s>`.

    Trả (input_ids, vị trí token ngữ cảnh đầu tiên). Tự ghép vì transformers 5.x đã bỏ
    `build_inputs_with_special_tokens`; test so khớp với kết quả `tokenizer(q, c)` của thư viện.
    """
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    input_ids = [cls_id, *q_ids, sep_id, sep_id, *c_ids, sep_id]
    return input_ids, len(q_ids) + 3


def _first_answer(example: dict) -> tuple[str, int] | None:
    """Lấy đáp án đầu tiên (text, answer_start), hoặc None nếu câu hỏi không có đáp án.

    Trường hợp biên: `answers` có thể rỗng hoặc `None` (vd. split test của bản mirror).
    Câu `is_impossible = true` luôn là None, kể cả khi có `plausible_answers`.
    """
    if example.get("is_impossible"):
        return None
    answers = example.get("answers") or {}
    texts = answers.get("text") or []
    starts = answers.get("answer_start") or []
    if not texts or not starts:
        return None
    return texts[0], int(starts[0])


def char_span_to_token_span(
    offsets: list[tuple[int, int] | None], start_char: int, end_char: int
) -> tuple[int, int]:
    """Ánh xạ đoạn ký tự [start_char, end_char) của đáp án sang (start_tok, end_tok) trong cửa sổ.

    `offsets` là offset của cửa sổ, `None` ở mọi token không thuộc ngữ cảnh.
    - Nếu đáp án không nằm trọn trong phần ngữ cảnh của cửa sổ thì trả (CLS, CLS).
    - start_tok: token ngữ cảnh đầu tiên có offset_end > start_char (token chứa ký tự đầu).
    - end_tok: token ngữ cảnh cuối cùng có offset_start < end_char (token chứa ký tự cuối).
    Cách này vẫn đúng khi biên đáp án rơi giữa một token (span token sẽ rộng hơn một chút).
    """
    ctx = [k for k, off in enumerate(offsets) if off is not None]
    if not ctx or offsets[ctx[0]][0] > start_char or offsets[ctx[-1]][1] < end_char:
        return CLS_INDEX, CLS_INDEX
    start_tok = next((k for k in ctx if offsets[k][1] > start_char), None)
    end_tok = next((k for k in reversed(ctx) if offsets[k][0] < end_char), None)
    if start_tok is None or end_tok is None or start_tok > end_tok:
        return CLS_INDEX, CLS_INDEX  # Chỉ xảy ra với đáp án rỗng; coi như không có đáp án.
    return start_tok, end_tok


def token_span_to_text(
    context: str, offsets: list[tuple[int, int] | None], start_tok: int, end_tok: int
) -> str:
    """Chiều ngược: span token → đoạn văn trong ngữ cảnh gốc. Span CLS (0, 0) → chuỗi rỗng."""
    if start_tok == CLS_INDEX and end_tok == CLS_INDEX:
        return ""
    start, end = offsets[start_tok], offsets[end_tok]
    if start is None or end is None:
        return ""
    return context[start[0] : end[1]]


def build_features(
    examples: list[dict],
    tokenizer: Any,
    max_length: int = 384,
    doc_stride: int = 128,
    max_question_tokens: int = 64,
) -> list[dict]:
    """Chia mọi bản ghi thành các cửa sổ. Mỗi phần tử trả về là một feature gồm:

    `input_ids`, `attention_mask` (đã pad tới max_length), `offset_mapping` (None ngoài ngữ
    cảnh), `example_index` (chỉ số bản ghi trong `examples`).
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Cần fast tokenizer (có offset_mapping). PhoBERT dùng phobert_align.")
    check_window_params(tokenizer, max_length, doc_stride, max_question_tokens)

    # Bỏ khoảng trắng đầu câu hỏi (một số câu ViQuAD có), tokenize theo lô cho nhanh.
    questions = [ex["question"].lstrip() for ex in examples]
    contexts = [ex["context"] for ex in examples]
    q_enc = tokenizer(questions, add_special_tokens=False)
    c_enc = tokenizer(contexts, add_special_tokens=False, return_offsets_mapping=True)

    features = []
    for ex_idx in range(len(examples)):
        q_ids = q_enc["input_ids"][ex_idx][:max_question_tokens]  # cắt câu hỏi quá dài
        c_ids = c_enc["input_ids"][ex_idx]
        c_offsets = [tuple(off) for off in c_enc["offset_mapping"][ex_idx]]
        features.extend(
            make_windows(tokenizer, ex_idx, q_ids, c_ids, c_offsets, max_length, doc_stride)
        )
    return features


def make_windows(
    tokenizer: Any,
    ex_idx: int,
    q_ids: list[int],
    c_ids: list[int],
    c_offsets: list[tuple[int, int] | None],
    max_length: int,
    doc_stride: int,
) -> list[dict]:
    """Chia token ngữ cảnh của MỘT bản ghi thành các cửa sổ và ghép với câu hỏi.

    `c_offsets[k]` là đoạn ký tự (trong ngữ cảnh gốc) của token ngữ cảnh thứ k, hoặc `None` nếu
    không xác định được. Dùng chung cho XLM-R (offset từ tokenizer) và PhoBERT (offset của từ
    chứa subword, xem `phobert_align`).
    """
    budget = context_budget(tokenizer, max_length, len(q_ids))
    windows = []
    for start in window_starts(len(c_ids), budget, doc_stride):
        win_ids = c_ids[start : start + budget]
        input_ids, ctx_offset = build_pair_ids(tokenizer, q_ids, win_ids)
        offsets: list[tuple[int, int] | None] = [None] * len(input_ids)
        offsets[ctx_offset : ctx_offset + len(win_ids)] = c_offsets[start : start + budget]
        n_pad = max_length - len(input_ids)
        windows.append(
            {
                "input_ids": input_ids + [tokenizer.pad_token_id] * n_pad,
                "attention_mask": [1] * len(input_ids) + [0] * n_pad,
                "offset_mapping": offsets + [None] * n_pad,
                "example_index": ex_idx,
            }
        )
    return windows


def prepare_train_features(
    examples: list[dict],
    tokenizer: Any,
    max_length: int = 384,
    doc_stride: int = 128,
    max_question_tokens: int = 64,
) -> dict[str, list]:
    """Tạo feature huấn luyện: input_ids, attention_mask, start_positions, end_positions.

    Một câu hỏi có thể sinh nhiều feature (một feature cho mỗi cửa sổ). Cột
    `example_index` cho biết feature thuộc bản ghi thứ mấy trong `examples`.
    """
    feats = build_features(examples, tokenizer, max_length, doc_stride, max_question_tokens)
    return train_columns(examples, feats)


def train_columns(examples: list[dict], features: list[dict]) -> dict[str, list]:
    """Gán nhãn (start, end) cho các feature và gom thành cột (dùng chung cho XLM-R và PhoBERT).

    `features` có định dạng của `build_features`: offset ký tự của token ngữ cảnh, `None` ở
    các token còn lại. Đáp án không nằm trọn trong cửa sổ, hoặc câu không có đáp án → (CLS, CLS).
    """
    out: dict[str, list] = {
        k: [] for k in ("input_ids", "attention_mask", "start_positions", "end_positions")
    }
    out["example_index"] = []
    for feat in features:
        answer = _first_answer(examples[feat["example_index"]])
        if answer is None:
            start_tok, end_tok = CLS_INDEX, CLS_INDEX
        else:
            text, start_char = answer
            start_tok, end_tok = char_span_to_token_span(
                feat["offset_mapping"], start_char, start_char + len(text)
            )
        out["input_ids"].append(feat["input_ids"])
        out["attention_mask"].append(feat["attention_mask"])
        out["start_positions"].append(start_tok)
        out["end_positions"].append(end_tok)
        out["example_index"].append(feat["example_index"])
    return out


def prepare_eval_features(
    examples: list[dict],
    tokenizer: Any,
    max_length: int = 384,
    doc_stride: int = 128,
    max_question_tokens: int = 64,
) -> dict[str, list]:
    """Tạo feature đánh giá: input_ids, attention_mask, example_id, offset_mapping.

    `offset_mapping` chỉ giữ offset của token ngữ cảnh; token câu hỏi, token đặc biệt và
    padding được đặt `None` để hậu xử lý không bao giờ chọn span nằm ngoài ngữ cảnh.
    `example_id` là `qid` của bản ghi gốc, dùng để gộp dự đoán của nhiều cửa sổ.
    """
    feats = build_features(examples, tokenizer, max_length, doc_stride, max_question_tokens)
    return eval_columns(examples, feats)


def eval_columns(examples: list[dict], features: list[dict]) -> dict[str, list]:
    """Gom feature đánh giá thành cột: input_ids, attention_mask, example_id, offset_mapping."""
    out: dict[str, list] = {
        k: [] for k in ("input_ids", "attention_mask", "example_id", "offset_mapping")
    }
    for feat in features:
        out["input_ids"].append(feat["input_ids"])
        out["attention_mask"].append(feat["attention_mask"])
        out["example_id"].append(examples[feat["example_index"]]["qid"])
        out["offset_mapping"].append(feat["offset_mapping"])
    return out
