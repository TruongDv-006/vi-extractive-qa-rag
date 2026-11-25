"""Test cho viqa.data.viquad (T1-TV1-04).

Dữ liệu trong file này do nhóm tự bịa, không lấy từ UIT-ViQuAD.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from viqa.data.viquad import (
    _normalize_unicode,
    assign_ids,
    compute_stats,
    fix_answer_start,
    load_raw,
    split_by_title,
)

CTX_HN = "Hà Nội là thủ đô của Việt Nam. Hà Nội có hồ Hoàn Kiếm."
CTX_HUE = "Huế từng là kinh đô của nhà Nguyễn từ năm 1802 đến năm 1945."


def _row(uid: str, title: str, context: str, question: str, answers=None, plausible=None):
    """Tạo một dòng giống định dạng phẳng của mirror HF."""
    return {
        "id": uid,
        "uit_id": f"uit_{uid}",
        "title": title,
        "context": context,
        "question": question,
        "answers": answers,
        "is_impossible": answers is None or not answers["text"],
        "plausible_answers": plausible,
    }


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


# ---------- chuẩn hóa ----------


def test_normalize_unicode_nfd_to_nfc_and_invisible():
    nfd = unicodedata.normalize("NFD", "Hà Nội")
    assert nfd != "Hà Nội"
    assert _normalize_unicode(nfd) == "Hà Nội"
    assert _normalize_unicode("Hà​ Nội﻿") == "Hà Nội"
    # Không gộp khoảng trắng (giữ offset)
    assert _normalize_unicode("a  b") == "a  b"


def test_normalize_unicode_idempotent():
    s = unicodedata.normalize("NFD", "thuỷ­điện  Hoà Bình")
    assert _normalize_unicode(_normalize_unicode(s)) == _normalize_unicode(s)


# ---------- fix_answer_start ----------


def test_fix_answer_start_exact():
    assert fix_answer_start(CTX_HN, "thủ đô", CTX_HN.index("thủ đô")) == CTX_HN.index("thủ đô")


@pytest.mark.parametrize("delta", [-1, 1, 3])
def test_fix_answer_start_off_by_some(delta):
    true = CTX_HN.index("Việt Nam")
    assert fix_answer_start(CTX_HN, "Việt Nam", true + delta) == true


def test_fix_answer_start_picks_nearest_occurrence():
    second = CTX_HN.index("Hà Nội", 1)
    assert fix_answer_start(CTX_HN, "Hà Nội", second + 1) == second
    assert fix_answer_start(CTX_HN, "Hà Nội", 1) == 0


def test_fix_answer_start_not_found_and_empty():
    assert fix_answer_start(CTX_HN, "Đà Nẵng", 0) == -1
    assert fix_answer_start(CTX_HN, "", 0) == -1


# ---------- load_raw ----------


def test_load_raw_flat_jsonl(tmp_path):
    ctx_nfd = unicodedata.normalize("NFD", CTX_HUE)
    start_nfd = ctx_nfd.index(unicodedata.normalize("NFD", "nhà Nguyễn"))
    rows = [
        # offset tính trên văn bản NFD, phải được ánh xạ sang NFC
        _row(
            "1",
            "Huế",
            ctx_nfd,
            "Huế là kinh đô của  triều đại nào? ",
            {"text": [unicodedata.normalize("NFD", "nhà Nguyễn")], "answer_start": [start_nfd]},
        ),
        # câu không đáp án, có plausible_answers
        _row(
            "2",
            "Huế",
            CTX_HUE,
            "Huế là thủ đô của nước nào hiện nay?",
            {"text": [], "answer_start": []},
            {"text": ["nhà Nguyễn"], "answer_start": [CTX_HUE.index("nhà Nguyễn")]},
        ),
        # offset lệch 1 ký tự → được sửa
        _row(
            "3",
            "Huế",
            CTX_HUE,
            "Nhà Nguyễn bắt đầu năm nào?",
            {"text": ["1802"], "answer_start": [CTX_HUE.index("1802") + 1]},
        ),
        # đáp án không có trong đoạn → bỏ cả câu
        _row("4", "Huế", CTX_HUE, "Câu hỏi hỏng?", {"text": ["Hà Nội"], "answer_start": [0]}),
    ]
    report: dict = {}
    recs = load_raw(_write(tmp_path / "train.jsonl", rows), "train", report)

    assert [r["qid"] for r in recs] == ["train_uit_1", "train_uit_2", "train_uit_3"]
    r1, r2, r3 = recs
    assert r1["context"] == CTX_HUE
    assert r1["question"] == "Huế là kinh đô của triều đại nào?"
    s = r1["answers"]["answer_start"][0]
    assert r1["context"][s : s + len("nhà Nguyễn")] == "nhà Nguyễn"

    assert r2["is_impossible"] is True
    assert r2["answers"] == {"text": [], "answer_start": []}
    assert r2["plausible_answers"]["text"] == ["nhà Nguyễn"]
    assert "plausible_answers" not in r1  # chỉ giữ khi có

    assert r3["answers"]["answer_start"] == [CTX_HUE.index("1802")]
    assert all(r["split_origin"] == "train" for r in recs)
    assert report["num_spans_fixed"] == 1
    assert report["num_spans_dropped"] == 1
    assert report["num_questions_dropped"] == 1


def test_load_raw_every_answer_matches_context(tmp_path):
    rows = [
        _row(
            str(i),
            "Hà Nội",
            CTX_HN,
            "Hồ nào?",
            {"text": ["hồ Hoàn Kiếm"], "answer_start": [CTX_HN.index("hồ Hoàn Kiếm") + i]},
        )
        for i in range(-2, 3)
    ]
    for r in load_raw(_write(tmp_path / "t.jsonl", rows), "dev"):
        for text, start in zip(r["answers"]["text"], r["answers"]["answer_start"], strict=True):
            assert r["context"][start : start + len(text)] == text


def test_load_raw_nested_squad_json(tmp_path):
    data = {
        "data": [
            {
                "title": "Hà Nội",
                "paragraphs": [
                    {
                        "context": CTX_HN,
                        "qas": [
                            {
                                "id": "q1",
                                "question": "Thủ đô của Việt Nam là gì?",
                                "answers": [{"text": "Hà Nội", "answer_start": 0}],
                                "is_impossible": False,
                            },
                            {
                                "id": "q2",
                                "question": "Hà Nội có bao nhiêu dân?",
                                "answers": [],
                                "plausible_answers": [],
                                "is_impossible": True,
                            },
                        ],
                    }
                ],
            }
        ]
    }
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    recs = load_raw(path, "dev")
    assert [r["qid"] for r in recs] == ["dev_q1", "dev_q2"]
    assert recs[1]["answers"] == {"text": [], "answer_start": []}
    assert "plausible_answers" not in recs[1]


def test_load_raw_rejects_bad_split_origin(tmp_path):
    with pytest.raises(ValueError):
        load_raw(_write(tmp_path / "t.jsonl", []), "test")


# ---------- assign_ids ----------


def _records() -> list[dict]:
    """Bản ghi tối thiểu: 2 bài, bài 'A' có 2 đoạn, một đoạn lặp lại ở câu hỏi khác."""
    base = {"question": "?", "answers": {"text": [], "answer_start": []}, "is_impossible": True}
    rows = [
        ("A", "đoạn A1"),
        ("A", "đoạn A2"),
        ("B", "đoạn B1"),
        ("A", "đoạn A1"),  # trùng hệt đoạn đầu tiên → dùng chung pid
    ]
    return [
        {"qid": f"q{i}", "title": t, "doc_id": "", "pid": "", "context": c, **base}
        for i, (t, c) in enumerate(rows)
    ]


def test_assign_ids_format_and_shared_pid():
    recs = assign_ids(_records())
    assert [r["doc_id"] for r in recs] == ["vqd_0000", "vqd_0000", "vqd_0001", "vqd_0000"]
    assert [r["pid"] for r in recs] == ["vq_0000_000", "vq_0000_001", "vq_0001_000", "vq_0000_000"]


def test_assign_ids_deterministic():
    a = [(r["doc_id"], r["pid"]) for r in assign_ids(_records())]
    b = [(r["doc_id"], r["pid"]) for r in assign_ids(_records())]
    assert a == b


# ---------- split_by_title ----------


def _many_titles(n_titles: int = 30, q_per_title: int = 3) -> list[dict]:
    return [
        {"qid": f"{t}_{q}", "title": f"Bài {t}", "context": f"đoạn {t}"}
        for t in range(n_titles)
        for q in range(q_per_title)
    ]


def test_split_by_title_no_overlap_and_ratio():
    train, val = split_by_title(_many_titles(), val_ratio=0.1, seed=42)
    t_train = {r["title"] for r in train}
    t_val = {r["title"] for r in val}
    assert not t_train & t_val
    assert len(t_val) == 3
    assert len(train) + len(val) == 90


def test_split_by_title_deterministic_and_order_independent():
    recs = _many_titles()
    _, val1 = split_by_title(recs, 0.1, 42)
    _, val2 = split_by_title(list(reversed(recs)), 0.1, 42)
    assert {r["title"] for r in val1} == {r["title"] for r in val2}
    _, val3 = split_by_title(recs, 0.1, 7)
    assert {r["title"] for r in val3} != {r["title"] for r in val1}


# ---------- compute_stats ----------


def test_compute_stats():
    recs = assign_ids(_records())
    recs[0]["is_impossible"] = False
    recs[0]["answers"] = {"text": ["đoạn A1"], "answer_start": [0]}
    s = compute_stats(recs)
    assert s["num_titles"] == 2
    assert s["num_paragraphs"] == 3
    assert s["num_questions"] == 4
    assert s["pct_impossible"] == 75.0
    assert s["avg_answer_syllables"] == 2.0
