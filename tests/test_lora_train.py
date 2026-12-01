"""Test phần thuần của `viqa.lora.train`: mask loss, bỏ mẫu dài, padding (CPU, không cần GPU)."""

from __future__ import annotations

import pytest

from viqa.lora.train import (
    IGNORE_INDEX,
    chat_template_ids,
    compat_training_kwargs,
    pad_batch,
    tokenize_sft_example,
    tokenize_sft_split,
)

PAD = 0


class FakeChatTokenizer:
    """Tokenizer giả: mỗi ký tự là một token (mã Unicode), template giống ChatML của Qwen."""

    pad_token_id = PAD

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in conversation)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return [ord(c) for c in text] if tokenize else text


class BrokenPrefixTokenizer(FakeChatTokenizer):
    """Template lỗi: prompt sinh ra không phải tiền tố của chuỗi đầy đủ."""

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        ids = super().apply_chat_template(
            conversation, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )
        return [*ids, 1] if add_generation_prompt else ids


class DictChatTokenizer(FakeChatTokenizer):
    """Giống transformers v5: `tokenize=True` trả dict (BatchEncoding), không phải list id."""

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        ids = super().apply_chat_template(
            conversation, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )
        return {"input_ids": ids, "attention_mask": [1] * len(ids)} if tokenize else ids


class BatchedChatTokenizer(FakeChatTokenizer):
    """Trả id có chiều batch [[...]] (như khi return_tensors được bật rồi gọi tolist)."""

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        ids = super().apply_chat_template(
            conversation, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )
        return [ids] if tokenize else ids


def _example(answer: str = "1765 [2]", is_impossible: bool = False, doc: str = "Đoạn văn.") -> dict:
    return {
        "id": "sft_q1",
        "messages": [
            {"role": "system", "content": "Trả lời dựa trên tài liệu."},
            {"role": "user", "content": f"[1] {doc}\nCâu hỏi: năm nào?"},
            {"role": "assistant", "content": answer},
        ],
        "is_impossible": is_impossible,
    }


def _decode(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


def test_only_assistant_answer_has_labels():
    tok = FakeChatTokenizer()
    item = tokenize_sft_example(_example(), tok, max_seq_len=10_000)
    labeled = [t for t, lab in zip(item["input_ids"], item["labels"], strict=True) if lab != -100]
    # Phần có nhãn = câu trả lời + thẻ kết thúc lượt (eos của Qwen) để mô hình học lúc dừng.
    assert _decode(labeled) == "1765 [2]<|im_end|>\n"
    # Nhãn khớp đúng token ở vị trí có nhãn (causal LM tự dịch 1 vị trí bên trong loss).
    assert all(
        lab in (IGNORE_INDEX, t) for t, lab in zip(item["input_ids"], item["labels"], strict=True)
    )


def test_prompt_part_is_fully_masked():
    tok = FakeChatTokenizer()
    ex = _example()
    item = tokenize_sft_example(ex, tok, max_seq_len=10_000)
    n_prompt = len(
        tok.apply_chat_template(ex["messages"][:-1], tokenize=True, add_generation_prompt=True)
    )
    assert item["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert IGNORE_INDEX not in item["labels"][n_prompt:]


def test_refusal_answer_is_learned():
    tok = FakeChatTokenizer()
    refusal = "Không tìm thấy thông tin trong tài liệu."
    item = tokenize_sft_example(_example(refusal, is_impossible=True), tok, max_seq_len=10_000)
    labeled = [
        t for t, lab in zip(item["input_ids"], item["labels"], strict=True) if lab != IGNORE_INDEX
    ]
    assert _decode(labeled).startswith(refusal)


def test_too_long_example_is_dropped_not_truncated():
    tok = FakeChatTokenizer()
    ex = _example()
    full_len = len(
        tok.apply_chat_template(ex["messages"], tokenize=True, add_generation_prompt=False)
    )
    assert tokenize_sft_example(ex, tok, max_seq_len=full_len) is not None
    assert tokenize_sft_example(ex, tok, max_seq_len=full_len - 1) is None


def test_broken_template_raises():
    with pytest.raises(ValueError, match="tiền tố"):
        tokenize_sft_example(_example(), BrokenPrefixTokenizer(), max_seq_len=10_000)


def test_last_turn_must_be_assistant():
    ex = _example()
    ex["messages"] = ex["messages"][:-1]
    with pytest.raises(ValueError, match="assistant"):
        tokenize_sft_example(ex, FakeChatTokenizer(), max_seq_len=10_000)


def test_split_stats_count_dropped_by_type():
    tok = FakeChatTokenizer()
    short = _example()
    long_has = _example(doc="x" * 500)
    long_noans = _example("Không tìm thấy thông tin trong tài liệu.", True, doc="y" * 500)
    limit = len(
        tok.apply_chat_template(short["messages"], tokenize=True, add_generation_prompt=False)
    )
    kept, stats = tokenize_sft_split([short, long_has, long_noans], tok, max_seq_len=limit)
    assert len(kept) == 1
    assert stats["n_total"] == 3
    assert stats["n_kept"] == 1
    assert stats["n_dropped_too_long"] == 2
    assert stats["dropped_by_type"] == {"has_ans": 1, "no_ans": 1}
    assert stats["answer_tokens_mean"] == len("1765 [2]<|im_end|>\n")


def test_pad_batch_right_padding():
    features = [
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [8], "labels": [8]},
    ]
    batch = pad_batch(features, pad_token_id=PAD)
    assert batch["input_ids"] == [[5, 6, 7], [8, PAD, PAD]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"] == [[-100, 6, 7], [8, -100, -100]]


@pytest.mark.parametrize("tok_cls", [DictChatTokenizer, BatchedChatTokenizer])
def test_chat_template_output_types_give_same_labels(tok_cls):
    # Lỗi thật trên Kaggle (transformers v5): apply_chat_template trả dict, list(dict) chỉ còn
    # tên khóa nên mọi mẫu bị báo "câu trả lời rỗng". Kết quả phải giống hệt tokenizer trả list.
    expected = tokenize_sft_example(_example(), FakeChatTokenizer(), max_seq_len=10_000)
    assert tokenize_sft_example(_example(), tok_cls(), max_seq_len=10_000) == expected


def test_chat_template_ids_rejects_non_integer_output():
    class TextTokenizer(FakeChatTokenizer):
        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            return "không phải id"

    with pytest.raises(TypeError, match="số nguyên"):
        chat_template_ids(TextTokenizer(), _example()["messages"], add_generation_prompt=True)


V4_FIELDS = {"warmup_ratio", "warmup_steps", "group_by_length"}
V5_FIELDS = {"warmup_steps", "train_sampling_strategy"}  # v5 bỏ warmup_ratio và group_by_length


def test_compat_training_kwargs_v4_keeps_old_names():
    kw = compat_training_kwargs(V4_FIELDS, warmup_ratio=0.03, group_by_length=True)
    assert kw == {"warmup_ratio": 0.03, "group_by_length": True}


def test_compat_training_kwargs_v5_uses_new_names():
    # Lỗi thật trên Kaggle: v5 không nhận warmup_ratio. warmup_steps phải là float (< 1 = tỉ lệ),
    # nếu là int 0 thì sẽ thành "0 bước warmup".
    kw = compat_training_kwargs(V5_FIELDS, warmup_ratio=0.03, group_by_length=True)
    assert kw == {"warmup_steps": 0.03, "train_sampling_strategy": "group_by_length"}
    assert isinstance(compat_training_kwargs(V5_FIELDS, warmup_ratio=0, group_by_length=False)[
        "warmup_steps"], float)
    assert compat_training_kwargs(V5_FIELDS, warmup_ratio=0.0, group_by_length=False)[
        "train_sampling_strategy"] == "random"


def test_compat_training_kwargs_rejects_bad_ratio():
    with pytest.raises(ValueError, match="warmup_ratio"):
        compat_training_kwargs(V5_FIELDS, warmup_ratio=1.5, group_by_length=True)
