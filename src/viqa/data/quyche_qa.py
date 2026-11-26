"""Kiểm tra nhãn tay và ánh xạ tham chiếu quy chế sang passage."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from viqa.text.normalize import normalize_for_match

_REF = re.compile(r"Điều\s+(\d+[A-Za-z]?)(?:\s*,?\s*Khoản\s+(\d+))?", re.IGNORECASE)
_TYPES = {"su_kien", "dieu_kien", "so_lieu", "quy_trinh", "khong_co"}


def validate_questions(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Từ chối nhãn lỗi/trùng; báo số lượng thực, không tự bù câu hỏi."""
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    for row in questions:
        for key in ("qid", "question", "answer", "type", "author"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"{row.get('qid')}: {key} phải là chuỗi")
        qid = row["qid"]
        text = normalize_for_match(row["question"])
        if not qid.strip() or not text or qid in seen_ids or text in seen_text:
            raise ValueError(f"Câu hỏi rỗng hoặc trùng qid/nội dung: {qid}")
        seen_ids.add(qid)
        seen_text.add(text)
        if type(row.get("answerable")) is not bool:
            raise ValueError(f"{qid}: answerable phải là bool")
        if row["author"] not in {"tv1", "tv2", "tv3"} or row["type"] not in _TYPES:
            raise ValueError(f"{qid}: author/type không hợp lệ")
        refs = row.get("article_refs")
        if not isinstance(refs, list) or any(
            not isinstance(ref, str) or not _REF.fullmatch(ref.strip()) for ref in refs
        ):
            raise ValueError(f"{qid}: article_refs không hợp lệ")
        if row["answerable"]:
            if not row["answer"].strip() or not refs or row["type"] == "khong_co":
                raise ValueError(f"{qid}: câu có đáp án cần answer và article_refs")
        elif row["answer"].strip() or refs or row["type"] != "khong_co":
            raise ValueError(f"{qid}: câu không có đáp án cần answer rỗng, refs=[], type=khong_co")
    count = len(questions)
    no_answer = sum(not row["answerable"] for row in questions)
    return {
        "n_questions": count,
        "n_answerable": count - no_answer,
        "n_unanswerable": no_answer,
        "authors": dict(Counter(row["author"] for row in questions)),
        "ready_for_benchmark": 60 <= count <= 90,
        "warnings": [] if 60 <= count <= 90 else ["Chưa đủ bộ 60–90 câu theo kế hoạch T2"],
    }


def build_qrels(
    questions: list[dict[str, Any]], corpus: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Ánh xạ Điều/Khoản; Điều ngắn giữ chung chunk vẫn tìm đúng Khoản."""
    validate_questions(questions)
    pids = [row["pid"] for row in corpus]
    if len(pids) != len(set(pids)):
        raise ValueError("Corpus có pid trùng")
    qrels = []
    for row in questions:
        matched_pids: list[str] = []
        for ref in row["article_refs"]:
            match = _REF.fullmatch(ref.strip())
            assert match is not None
            article, clause = match.groups()
            matches = [
                item
                for item in corpus
                if str(item["meta"]["article_number"]).lower() == article.lower()
                and (
                    clause is None
                    or str(item["meta"].get("clause_number")) == clause
                    or clause in item["meta"].get("clause_numbers", [])
                )
            ]
            if row.get("document_id"):
                matches = [item for item in matches if item["doc_id"] == row["document_id"]]
            if not matches or len({item["doc_id"] for item in matches}) > 1:
                raise ValueError(f"{row['qid']}: tham chiếu thiếu hoặc mơ hồ: {ref}")
            matched_pids.extend(item["pid"] for item in matches)
        qrels.append(
            {
                "qid": row["qid"],
                "question": row["question"],
                "pids": list(dict.fromkeys(matched_pids)),
                "answerable": row["answerable"],
                "answers": [row["answer"]] if row["answerable"] else [],
                "meta": {"article_refs": row["article_refs"], "author": row["author"]},
            }
        )
    return qrels
