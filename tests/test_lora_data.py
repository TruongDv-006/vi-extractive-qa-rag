"""Test cho viqa.lora.data (T2-TV1-07): dữ liệu SFT cho QLoRA.

Chạy trên CPU với data/samples/viquad_sample.jsonl. Prompt builder và retriever là **hàm giả**
(không import code TV2/TV3), nhưng prompt giả dùng cùng định dạng `[i] (title) text` như
`generation/prompts.py` để kiểm tra được vị trí đoạn đúng.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from viqa.lora.data import (
    REFUSAL,
    answer_texts,
    build_sft_example,
    build_sft_split,
    check_no_leakage,
    compute_quotas,
    contains_answer,
    passages_from_records,
    select_distractors,
    split_train_for_sft,
    validate_sft_example,
)

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "viquad_sample.jsonl"
_LINE_RE = re.compile(r"^\[(\d+)\] \((.*?)\) (.*)$")


def _load_sample() -> list[dict[str, Any]]:
    with SAMPLE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _extra_passages() -> list[dict[str, Any]]:
    """Thêm vài đoạn giả (cùng định dạng bản ghi QA) để kho đủ lớn cho 4 đoạn nhiễu."""
    texts = [
        "Sông Hồng chảy qua nhiều tỉnh miền Bắc Việt Nam.",
        "Hà Nội là thủ đô của Việt Nam từ năm 1010 dưới thời nhà Lý.",
        "Phở là món ăn truyền thống nổi tiếng của Việt Nam.",
        "Vịnh Hạ Long được UNESCO công nhận là di sản thiên nhiên thế giới.",
        "Trận Bạch Đằng là một trận thủy chiến nổi tiếng trong lịch sử Việt Nam.",
    ]
    return [
        {
            "qid": f"fake_q{i}",
            "title": f"Giả {i}",
            "doc_id": f"fake_{i:04d}",
            "pid": f"fake_{i:04d}_000",
            "context": t,
            "question": "?",
            "answers": {"text": [], "answer_start": []},
            "is_impossible": True,
            "split_origin": "train",
        }
        for i, t in enumerate(texts)
    ]


def fake_format_prompt(question: str, docs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Giả lập build_prompt v1 (mode rag, không few-shot): cùng template phần user."""
    lines = "\n".join(f"[{i}] ({d['title']}) {d['text']}" for i, d in enumerate(docs, start=1))
    user = f"Tài liệu:\n{lines}\n\nCâu hỏi: {question}\nTrả lời:"
    return [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": user}]


def make_fake_retriever(passages: dict[str, dict[str, Any]]):
    """Retriever giả: xếp theo số âm tiết chung với câu hỏi, hòa điểm thì theo pid."""

    def retrieve(question: str, k: int) -> list[str]:
        q = set(question.lower().split())
        scored = sorted(
            passages.values(),
            key=lambda p: (-len(q & set(p["text"].lower().split())), p["pid"]),
        )
        return [p["pid"] for p in scored[:k]]

    return retrieve


def _parse_docs(example: dict[str, Any]) -> list[tuple[str, str]]:
    """Tách lượt user thành [(title, text)] theo thứ tự [1]..[k]."""
    user = example["messages"][-2]["content"]
    docs = []
    for line in user.splitlines():
        m = _LINE_RE.match(line)
        if m:
            assert int(m.group(1)) == len(docs) + 1
            docs.append((m.group(2), m.group(3)))
    return docs


@pytest.fixture(scope="module")
def setup():
    records = _load_sample()
    pool_records = records + _extra_passages()
    passages = passages_from_records(pool_records)
    return records, passages, make_fake_retriever(passages)


def _build(setup, **kwargs):
    records, passages, retrieve = setup
    params = {"n_examples": 100, "n_candidates": 20, "seed": 42}
    params.update(kwargs)
    return build_sft_split(records, passages, retrieve, fake_format_prompt, **params)


def test_schema_and_validation(setup):
    examples, stats = _build(setup)
    by_qid = {r["qid"]: r for r in setup[0]}
    assert stats["n_examples"] == len(examples) > 0
    for ex in examples:
        validate_sft_example(ex)
        assert ex["id"] == f"sft_{ex['source_qid']}"
        assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
        assert ex["prompt_version"] == "v1"
        assert ex["is_impossible"] == by_qid[ex["source_qid"]]["is_impossible"]
        assert "Câu hỏi: " + by_qid[ex["source_qid"]]["question"] in ex["messages"][1]["content"]
    assert len({ex["id"] for ex in examples}) == len(examples)


def test_citation_matches_gold_position(setup):
    examples, _ = _build(setup)
    by_qid = {r["qid"]: r for r in setup[0]}
    for ex in examples:
        rec = by_qid[ex["source_qid"]]
        docs = _parse_docs(ex)
        # Đoạn ở vị trí gold_position chính là đoạn gốc của câu hỏi.
        assert docs[ex["gold_position"] - 1] == (rec["title"], rec["context"])
        if not ex["is_impossible"]:
            reply = ex["messages"][-1]["content"]
            assert reply == f"{rec['answers']['text'][0]} [{ex['gold_position']}]"


def test_noans_reply_is_standard_refusal(setup):
    examples, stats = _build(setup)
    noans = [ex for ex in examples if ex["is_impossible"]]
    assert noans and stats["n_no_ans"] == len(noans)
    assert all(ex["messages"][-1]["content"] == REFUSAL for ex in noans)
    assert REFUSAL == "Không tìm thấy thông tin trong tài liệu."


def test_distractor_count_in_range(setup):
    examples, stats = _build(setup, n_distractors_min=2, n_distractors_max=4)
    counts = [len(_parse_docs(ex)) - 1 for ex in examples]
    assert all(2 <= c <= 4 for c in counts)
    assert sum(stats["n_distractors"].values()) == len(examples)


def test_no_distractor_contains_answer(setup):
    examples, _ = _build(setup)
    by_qid = {r["qid"]: r for r in setup[0]}
    for ex in examples:
        rec = by_qid[ex["source_qid"]]
        for i, (_, text) in enumerate(_parse_docs(ex), start=1):
            if i != ex["gold_position"]:
                assert not contains_answer(text, answer_texts(rec))


def test_select_distractors_drops_planted_answer_passage():
    passages = {
        "a": {"pid": "a", "doc_id": "d1", "title": "A", "text": "Ông sinh năm 1765 ở Huế."},
        "b": {"pid": "b", "doc_id": "d2", "title": "B", "text": "Đoạn không liên quan."},
        "c": {"pid": "c", "doc_id": "d0", "title": "C", "text": "Cùng bài với đoạn gốc."},
        "d": {"pid": "d", "doc_id": "d3", "title": "D", "text": "Năm 17650 là năm giả."},
    }
    counter: Counter = Counter()
    chosen = select_distractors(
        ["gold", "a", "x_val", "c", "b", "b", "d"],
        "gold",
        passages,
        ["1765"],
        n=3,
        exclude_doc_id="d0",
        counter=counter,
    )
    # "a" chứa đáp án, "x_val" không có trong kho train, "c" cùng bài; "17650" không khớp "1765".
    assert [p["pid"] for p in chosen] == ["b", "d"]
    assert counter == Counter(
        {"dropped_contains_answer": 1, "dropped_not_in_pool": 1, "dropped_same_doc": 1}
    )


def test_contains_answer_normalization():
    assert contains_answer("Năm 938, ông đánh bại quân Nam Hán.", ["năm 938"])
    assert contains_answer("Hiệp định ký tại Hoà Bình.", ["Hòa Bình"])  # dấu thanh kiểu mới/cũ
    assert not contains_answer("Năm 1938 có sự kiện.", ["938"])
    assert not contains_answer("abc", ["...", ""])


def test_deterministic_with_seed(setup):
    a, _ = _build(setup, seed=42)
    b, _ = _build(setup, seed=42)
    c, _ = _build(setup, seed=7)
    assert a == b
    assert a != c


def test_gold_position_is_shuffled(setup):
    _, stats = _build(setup)
    assert len(stats["gold_position"]) > 1  # đoạn đúng không luôn ở [1]


def test_no_val_test_qid_leaks(setup):
    records, passages, retrieve = setup
    forbidden = {records[0]["qid"], "dev_uit_000001"}
    with pytest.raises(ValueError, match="lọt vào"):
        build_sft_split(
            records, passages, retrieve, fake_format_prompt, n_examples=10, forbidden_qids=forbidden
        )
    clean = [r for r in records if r["qid"] not in forbidden]
    examples, _ = build_sft_split(
        clean, passages, retrieve, fake_format_prompt, n_examples=100, forbidden_qids=forbidden
    )
    assert examples
    assert not {ex["source_qid"] for ex in examples} & forbidden
    check_no_leakage(["train_uit_1"], ["dev_uit_1"])
    with pytest.raises(ValueError):
        check_no_leakage(["vq_0001_000"], ["vq_0001_000"])


def test_sft_val_split_by_title_is_disjoint(setup):
    records = setup[0]
    train, val = split_train_for_sft(records, val_title_ratio=0.2, seed=42)
    assert val and train
    assert not {r["title"] for r in train} & {r["title"] for r in val}
    assert not {r["qid"] for r in train} & {r["qid"] for r in val}
    assert len(train) + len(val) == len(records)


def test_unanswerable_ratio_quota(setup):
    records = setup[0]
    n_noans = sum(r["is_impossible"] for r in records)
    assert compute_quotas(records, len(records), None) == (len(records) - n_noans, n_noans)
    assert compute_quotas(records, 20, 0.25) == (15, 5)
    assert compute_quotas(records, 20, 1.0) == (20 - n_noans, n_noans)  # không vượt pool
    with pytest.raises(ValueError):
        compute_quotas(records, 20, 1.5)
    _, stats = _build(setup, n_examples=20, unanswerable_ratio=0.25)
    assert stats["n_no_ans"] == 5 and stats["n_has_ans"] == 15


def test_skips_when_not_enough_distractors(setup):
    records, passages, _ = setup
    examples, stats = build_sft_split(
        records, passages, lambda q, k: [], fake_format_prompt, n_examples=10
    )
    assert examples == [] and stats["skipped_few_distractors"] > 0


def test_validate_rejects_bad_examples(setup):
    records, passages, _ = setup
    rec = next(r for r in records if not r["is_impossible"])
    others = [p for pid, p in passages.items() if pid != rec["pid"]][:2]
    ex = build_sft_example(rec, others, fake_format_prompt, random.Random(0), "v1")
    validate_sft_example(ex)
    wrong = json.loads(json.dumps(ex))
    wrong["gold_position"] = ex["gold_position"] % 3 + 1
    with pytest.raises(ValueError, match="gold_position"):
        validate_sft_example(wrong)
    wrong = json.loads(json.dumps(ex))
    wrong["is_impossible"] = True
    with pytest.raises(ValueError, match="phải trả lời"):
        validate_sft_example(wrong)
    wrong = json.loads(json.dumps(ex))
    del wrong["source_qid"]
    with pytest.raises(ValueError, match="thiếu"):
        validate_sft_example(wrong)
