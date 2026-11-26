"""Đọc và phân tích cấu trúc văn bản quy chế đào tạo."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

try:  # PyMuPDF đổi tên module từ fitz sang pymupdf ở các bản mới.
    import pymupdf
except ImportError:  # pragma: no cover - tương thích PyMuPDF 1.x cũ hơn.
    import fitz as pymupdf


_CHAPTER_RE = re.compile(r"^\s*CHƯƠNG\s+([IVXLCDM]+|\d+)\b\.?\s*(.*)$", re.IGNORECASE)
_ARTICLE_RE = re.compile(r"^\s*Điều\s+(\d+[A-Za-z]?)\s*[.:]\s*(.*)$", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"^\s*(\d+)\.\s+(.+)$")
_POINT_RE = re.compile(r"^\s*([a-zđ])\)\s+(.+)$", re.IGNORECASE)
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:Trang\s*)?\d+\s*(?:/\s*\d+)?\s*$", re.IGNORECASE)


def extract_text(path: str | Path) -> list[dict[str, Any]]:
    """Trích văn bản theo từng trang từ PDF hoặc DOCX có lớp text."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        document = pymupdf.open(source)
        try:
            return [
                {"page": page_number, "text": page.get_text("text")}
                for page_number, page in enumerate(document, start=1)
            ]
        finally:
            document.close()
    if suffix == ".docx":
        from docx import Document

        document = Document(source)
        return [{"page": 1, "text": "\n".join(p.text for p in document.paragraphs)}]
    raise ValueError(f"Chỉ hỗ trợ PDF/DOCX, nhận được: {source.name}")


def detect_legacy_encoding(text: str) -> bool:
    """Phát hiện thô các dấu hiệu phổ biến của font VNI/TCVN3."""
    return bool(re.search(r"[µ¸¶·¹¨©ª«®¬®]", text))


def clean(text: str) -> str:
    """Chuẩn hóa NFC, loại số trang và nối các dòng bị xuống hàng giữa câu."""
    cleaned_lines: list[str] = []
    for raw_line in unicodedata.normalize("NFC", text).replace("\u00ad", "").splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line or _PAGE_NUMBER_RE.fullmatch(line):
            continue
        cleaned_lines.append(line)

    joined: list[str] = []
    for line in cleaned_lines:
        is_heading = bool(
            _CHAPTER_RE.match(line)
            or _ARTICLE_RE.match(line)
            or _CLAUSE_RE.match(line)
            or _POINT_RE.match(line)
        )
        if joined and not is_heading and not joined[-1].endswith((".", ";", ":", "?", "!")):
            joined[-1] = f"{joined[-1]} {line}"
        else:
            joined.append(line)
    return "\n".join(joined)


def parse_structure(pages: list[dict[str, Any]], document_id: str) -> list[dict[str, Any]]:
    """Nhận diện Chương → Điều → Khoản → Điểm trong các trang đã trích xuất."""
    articles: list[dict[str, Any]] = []
    chapter: str | None = None
    current: dict[str, Any] | None = None
    current_clause: dict[str, Any] | None = None

    for page in pages:
        page_number = int(page["page"])
        for line in clean(str(page["text"])).splitlines():
            chapter_match = _CHAPTER_RE.match(line)
            if chapter_match:
                chapter = f"Chương {chapter_match.group(1).upper()}"
                continue
            article_match = _ARTICLE_RE.match(line)
            if article_match:
                current = {
                    "document_id": document_id,
                    "chapter": chapter,
                    "number": article_match.group(1),
                    "title": article_match.group(2).strip(),
                    "page_start": page_number,
                    "preamble": [],
                    "clauses": [],
                }
                articles.append(current)
                current_clause = None
                continue
            if current is None:
                continue
            clause_match = _CLAUSE_RE.match(line)
            if clause_match:
                current_clause = {
                    "number": clause_match.group(1),
                    "text": clause_match.group(2),
                    "points": [],
                }
                current["clauses"].append(current_clause)
                continue
            point_match = _POINT_RE.match(line)
            if point_match and current_clause is not None:
                current_clause["points"].append(
                    {"label": point_match.group(1).lower(), "text": point_match.group(2)}
                )
                continue
            if current_clause is None:
                current["preamble"].append(line)
            elif current_clause["points"]:
                current_clause["points"][-1]["text"] += f" {line}"
            else:
                current_clause["text"] += f" {line}"
    return articles
