"""Chia quy chế thành các passage ổn định cho retrieval và RAG."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any


def make_chunk_id(document_id: str, article_number: str, clause_number: str | None = None) -> str:
    """Tạo PID có thể tái lập từ văn bản, Điều và (nếu cần) Khoản."""
    safe_document = re.sub(r"[^a-z0-9]+", "-", document_id.lower()).strip("-")
    safe_article = re.sub(r"[^a-z0-9]+", "-", article_number.lower()).strip("-")
    pid = f"quyche:{safe_document}:dieu-{safe_article}"
    return f"{pid}:khoan-{clause_number}" if clause_number else pid


def _article_heading(article: dict[str, Any]) -> str:
    title = article.get("title", "").strip()
    return f"Điều {article['number']}. {title}".rstrip()


def _clause_text(clause: dict[str, Any]) -> str:
    points = " ".join(f"{point['label']}) {point['text']}" for point in clause.get("points", []))
    return f"{clause['number']}. {clause['text']} {points}".strip()


def sliding_window(text: str, size: int, stride: int) -> list[str]:
    """Fallback chia theo từ; giữ nguyên thứ tự, không dùng để thay cấu trúc Điều."""
    words = text.split()
    if size <= 0 or stride <= 0:
        raise ValueError("size và stride phải dương")
    return [
        " ".join(words[start : start + size])
        for start in range(0, len(words), stride)
        if words[start : start + size]
    ]


def chunk_by_structure(
    articles: Iterable[dict[str, Any]], max_words: int = 300
) -> list[dict[str, Any]]:
    """Mỗi Điều ngắn là một chunk; Điều dài được tách theo Khoản với tiền tố Điều."""
    if max_words <= 0:
        raise ValueError("max_words phải dương")
    chunks: list[dict[str, Any]] = []
    for article in articles:
        heading = _article_heading(article)
        body_parts = [
            *article.get("preamble", []),
            *(_clause_text(c) for c in article.get("clauses", [])),
        ]
        whole_text = " ".join([heading, *body_parts]).strip()
        meta_base = {
            "document_id": article["document_id"],
            "chapter": article.get("chapter"),
            "article_number": str(article["number"]),
            "page_start": article.get("page_start"),
        }
        if len(whole_text.split()) <= max_words or not article.get("clauses"):
            chunks.append(
                {
                    "pid": make_chunk_id(article["document_id"], str(article["number"])),
                    "doc_id": article["document_id"],
                    "title": heading,
                    "text": whole_text,
                    "source": "quyche",
                    "meta": {
                        **meta_base,
                        "clause_numbers": [str(c["number"]) for c in article.get("clauses", [])],
                    },
                }
            )
            continue
        for clause in article["clauses"]:
            clause_text = " ".join([heading, *article.get("preamble", []), _clause_text(clause)])
            chunks.append(
                {
                    "pid": make_chunk_id(
                        article["document_id"], str(article["number"]), str(clause["number"])
                    ),
                    "doc_id": article["document_id"],
                    "title": heading,
                    "text": clause_text,
                    "source": "quyche",
                    "meta": {**meta_base, "clause_number": str(clause["number"])},
                }
            )
    return chunks
