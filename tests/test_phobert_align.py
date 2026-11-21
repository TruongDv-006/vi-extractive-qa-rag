"""Test cho viqa.qa.phobert_align (không cần Java: dùng bộ tách từ giả).

Bộ tách từ giả mô phỏng đầu ra RDRSegmenter: tách dấu câu khỏi chữ và nối âm tiết của một số
từ ghép bằng `_`. Phần dùng tokenizer PhoBERT thật được bỏ qua khi không tải được (offline).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from viqa.qa.phobert_align import (
    align_words,
    alignment_report,
    build_phobert_features,
    prepare_eval_features,
    prepare_train_features,
    segment_words,
    syllable_segmenter,
)
from viqa.qa.preprocess import CLS_INDEX, token_span_to_text

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples" / "viquad_sample.jsonl"
COMPOUNDS = ["Hà Nội", "thủ đô", "Việt Nam", "dân số", "thành phố", "Hồ Chí Minh"]


def fake_segment(text: str) -> str:
    """Tách dấu câu thành token riêng rồi nối các từ ghép trong COMPOUNDS bằng `_`."""
    text = re.sub(r"([^\w\s])", r" \1 ", text)
    for comp in sorted(COMPOUNDS, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(comp)}(?!\w)", comp.replace(" ", "_"), text)
    return " ".join(text.split())


# ---------------------------------------------------------------- align_words
def test_align_words_basic() -> None:
    text = "Hà Nội là thủ đô."
    words = ["Hà_Nội", "là", "thủ_đô", "."]
    assert align_words(text, words) == [(0, 6), (7, 9), (10, 16), (16, 17)]


def test_align_words_extra_whitespace_between_syllables() -> None:
    text = "Hà  Nội\nlà"
    spans = align_words(text, ["Hà_Nội", "là"])
    assert spans == [(0, 7), (8, 10)]
    assert text[spans[0][0] : spans[0][1]] == "Hà  Nội"


def test_align_words_unmatched_word_is_none_and_rest_still_aligns() -> None:
    # Bộ tách từ đổi ký tự (vd. "…" thành "...") → từ đó không căn được, các từ sau vẫn đúng.
    text = "Chờ… rồi đi"
    spans = align_words(text, ["Chờ", "...", "rồi", "đi"])
    assert spans[0] == (0, 3) and spans[1] is None
    assert spans[2] == (5, 8) and spans[3] == (9, 11)


def test_align_words_compound_must_be_contiguous() -> None:
    # "thủ_đô" không được khớp hai âm tiết cách nhau bởi chữ khác.
    assert align_words("thủ x đô", ["thủ_đô"]) == [None]


def test_align_words_literal_underscore() -> None:
    assert align_words("biến my_var", ["biến", "my_var"]) == [(0, 4), (5, 11)]


def test_align_words_tolerates_tone_position_change() -> None:
    # RDRSegmenter đổi "Cộng hòa" (kiểu cũ) thành "Cộng_hoà" (kiểu mới); offset vẫn trên bản gốc.
    text = "nước Cộng hòa, sức khỏe"
    spans = align_words(text, ["nước", "Cộng_hoà", ",", "sức_khoẻ"])
    assert [text[s:e] for s, e in spans] == ["nước", "Cộng hòa", ",", "sức khỏe"]


def test_segment_words_splits_glued_punctuation_but_keeps_numbers() -> None:
    def rdr_like(text: str) -> str:  # giả lập RDRSegmenter để nguyên các token dính dấu câu
        return "quý_tộc Ý. 30 dặm.Mỗi yếu-bị 8.435.700 9,5% Hà_Nội"

    assert segment_words("bất kỳ", rdr_like) == [
        "quý_tộc", "Ý", ".", "30", "dặm", ".", "Mỗi", "yếu", "-", "bị", "8.435.700", "9,5", "%",
        "Hà_Nội",
    ]
    assert segment_words("   ", rdr_like) == []


# ---------------------------------------------------------------- alignment_report
def test_report_counts_boundary_expansion() -> None:
    ex = {"qid": "q1", "context": "Hà Nội là thủ đô.", "question": "?",
          "answers": {"text": ["Nội"], "answer_start": [3]}, "is_impossible": False}
    rep = alignment_report([ex], fake_segment)
    assert rep["expanded"] == 1 and rep["exact"] == 0 and rep["em_match"] == 0
    assert rep["mismatch_examples"][0]["recovered"] == "Hà Nội"


def test_report_exact_and_skips_impossible() -> None:
    exs = [
        {"qid": "q1", "context": "Hà Nội là thủ đô.", "question": "?",
         "answers": {"text": ["thủ đô"], "answer_start": [10]}, "is_impossible": False},
        {"qid": "q2", "context": "Hà Nội là thủ đô.", "question": "?",
         "answers": {"text": [], "answer_start": []}, "is_impossible": True},
    ]
    rep = alignment_report(exs, fake_segment)
    assert rep["n_answers"] == 1 and rep["exact"] == 1 and rep["exact_rate"] == 100.0


def _samples() -> list[dict]:
    with SAMPLES.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_report_on_samples_recovers_answers() -> None:
    # DoD T2-TV1-03: ≥ 99% đáp án khôi phục đúng. Bộ tách giả chỉ nối vài từ ghép nên lệch biên
    # rất hiếm; với RDRSegmenter thật, con số được đo trên Kaggle và ghi vào data card.
    rep = alignment_report(_samples(), fake_segment)
    assert rep["lost"] == 0 and rep["n_unaligned_words"] == 0
    assert rep["exact_rate"] >= 99.0, rep["mismatch_examples"]


def test_syllable_segmenter_splits_punctuation_only() -> None:
    assert syllable_segmenter("Hà Nội, năm 944.") == "Hà Nội , năm 944 ."
    assert syllable_segmenter("sắt(III) oxit") == "sắt ( III ) oxit"
    rep = alignment_report(_samples(), syllable_segmenter)
    assert rep["exact_rate"] >= 99.0, rep["mismatch_examples"]


# ---------------------------------------------------------------- feature với tokenizer thật
@pytest.fixture(scope="module")
def tokenizer():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
    except Exception as exc:  # noqa: BLE001 — offline hoặc HF Hub lỗi
        pytest.skip(f"Không tải được tokenizer PhoBERT: {exc}")


def test_rejects_max_length_over_256(tokenizer) -> None:
    with pytest.raises(ValueError, match="256"):
        build_phobert_features(_samples()[:1], tokenizer, fake_segment, max_length=384)


def test_features_fit_256_and_use_segmented_words(tokenizer) -> None:
    ex = {"qid": "q1", "question": "Thủ đô của Việt Nam là gì?",
          "context": "Hà Nội là thủ đô của Việt Nam.", "answers": {"text": ["Hà Nội"],
          "answer_start": [0]}, "is_impossible": False}
    feats = build_phobert_features([ex], tokenizer, fake_segment, max_length=64, doc_stride=16,
                                   max_question_tokens=16)
    assert len(feats) == 1
    ids = feats[0]["input_ids"]
    assert len(ids) == 64 and ids[0] == tokenizer.cls_token_id
    # "Hà_Nội" là MỘT từ trong vocab PhoBERT → một subword, offset là cả từ.
    assert tokenizer.convert_tokens_to_ids("Hà_Nội") in ids
    hn = ids.index(tokenizer.convert_tokens_to_ids("Hà_Nội"))
    assert feats[0]["offset_mapping"][hn] == (0, 6)


def test_round_trip_labels_on_samples(tokenizer) -> None:
    # Nhãn subword của mọi cửa sổ chứa trọn đáp án phải cắt lại đúng nguyên văn đáp án.
    examples = _samples()
    cols = prepare_train_features(examples, tokenizer, fake_segment, max_length=128,
                                  doc_stride=32)
    feats = build_phobert_features(examples, tokenizer, fake_segment, max_length=128,
                                   doc_stride=32)
    n_pos, n_ok = 0, 0
    for i, feat in enumerate(feats):
        s, e = cols["start_positions"][i], cols["end_positions"][i]
        if (s, e) == (CLS_INDEX, CLS_INDEX):
            continue
        ex = examples[feat["example_index"]]
        n_pos += 1
        n_ok += token_span_to_text(ex["context"], feat["offset_mapping"], s, e) \
            == ex["answers"]["text"][0]
    assert n_pos > 0 and n_ok / n_pos >= 0.99


def test_every_answerable_example_has_a_positive_window(tokenizer) -> None:
    examples = _samples()
    cols = prepare_train_features(examples, tokenizer, fake_segment, max_length=128,
                                  doc_stride=32)
    positive = {cols["example_index"][i] for i, s in enumerate(cols["start_positions"]) if s}
    answerable = {i for i, ex in enumerate(examples) if not ex.get("is_impossible")}
    assert answerable <= positive


def test_eval_features_columns(tokenizer) -> None:
    examples = _samples()[:5]
    cols = prepare_eval_features(examples, tokenizer, syllable_segmenter, max_length=128,
                                 doc_stride=32)
    assert set(cols) == {"input_ids", "attention_mask", "example_id", "offset_mapping"}
    assert set(cols["example_id"]) == {ex["qid"] for ex in examples}
