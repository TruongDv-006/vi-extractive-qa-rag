"""Kiểm tra data/samples/viquad_sample.jsonl đúng schema 3.1 (docs/03) và đúng span.

Task: T1-TV1-03. File mẫu do nhóm tự soạn, được các module khác dùng làm fixture, nên mọi
lỗi schema ở đây sẽ lan sang test của TV2, TV3. Test chỉ dùng thư viện chuẩn.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "samples" / "viquad_sample.jsonl"

# Trường bắt buộc theo schema 3.1 và kiểu dữ liệu tương ứng.
REQUIRED_FIELDS = {
    "qid": str,
    "title": str,
    "doc_id": str,
    "pid": str,
    "context": str,
    "question": str,
    "answers": dict,
    "is_impossible": bool,
    "split_origin": str,
}
OPTIONAL_FIELDS = {"plausible_answers": dict}


@pytest.fixture(scope="module")
def records() -> list[dict]:
    """Đọc toàn bộ file mẫu (UTF-8, mỗi dòng một object)."""
    with SAMPLE_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_span_obj(obj: dict, context: str) -> None:
    """Một object đáp án phải có 2 danh sách cùng độ dài và mọi span khớp nguyên văn context."""
    assert set(obj) == {"text", "answer_start"}
    assert len(obj["text"]) == len(obj["answer_start"])
    for text, start in zip(obj["text"], obj["answer_start"], strict=True):
        assert isinstance(text, str) and text
        assert isinstance(start, int) and start >= 0
        assert context[start : start + len(text)] == text


def test_size_and_ratio(records: list[dict]) -> None:
    """30–50 câu, trong đó ít nhất 8 câu không có đáp án."""
    assert 30 <= len(records) <= 50
    assert sum(r["is_impossible"] for r in records) >= 8


def test_schema_fields(records: list[dict]) -> None:
    """Đủ trường bắt buộc, đúng kiểu, không có trường lạ."""
    allowed = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)
    for r in records:
        assert set(r) <= allowed, f"{r.get('qid')}: trường lạ {set(r) - allowed}"
        for key, typ in {**REQUIRED_FIELDS, **OPTIONAL_FIELDS}.items():
            if key in REQUIRED_FIELDS:
                assert key in r, f"{r.get('qid')}: thiếu {key}"
            if key in r:
                assert isinstance(r[key], typ), f"{r['qid']}: {key} sai kiểu"
        assert r["split_origin"] in {"train", "dev"}


def test_unique_qid(records: list[dict]) -> None:
    qids = [r["qid"] for r in records]
    assert len(qids) == len(set(qids))


def test_text_is_nfc(records: list[dict]) -> None:
    """Văn bản lưu trữ phải ở dạng NFC (docs/03 §2)."""
    for r in records:
        for key in ("title", "context", "question"):
            assert unicodedata.normalize("NFC", r[key]) == r[key], f"{r['qid']}: {key} không NFC"


def test_answer_spans_match_context(records: list[dict]) -> None:
    for r in records:
        _check_span_obj(r["answers"], r["context"])
        if "plausible_answers" in r:
            _check_span_obj(r["plausible_answers"], r["context"])


def test_impossible_consistency(records: list[dict]) -> None:
    """Câu không đáp án: answers rỗng. Câu có đáp án: ít nhất 1 đáp án, không có plausible."""
    for r in records:
        if r["is_impossible"]:
            assert r["answers"] == {"text": [], "answer_start": []}, r["qid"]
        else:
            assert len(r["answers"]["text"]) >= 1, r["qid"]
            assert "plausible_answers" not in r, r["qid"]


def test_ids_consistent_per_document(records: list[dict]) -> None:
    """Cùng title thì cùng doc_id, pid, context và split_origin (split theo bài viết)."""
    by_title: dict[str, tuple] = {}
    for r in records:
        key = (r["doc_id"], r["pid"], r["context"], r["split_origin"])
        assert by_title.setdefault(r["title"], key) == key, r["qid"]
        assert r["pid"].startswith(r["doc_id"] + "_")
