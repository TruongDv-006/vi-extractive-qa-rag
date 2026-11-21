"""Hậu xử lý đầu ra sinh từ LLM cho hệ thống RAG và Closed-book.

Theo đặc tả docs/modules/05-sinh-cau-tra-loi-va-rag.md §5.3.
- Tách câu trả lời, loại bỏ tiền tố và phần lặp lại prompt.
- Trích xuất chỉ số trích dẫn [i] và ánh xạ sang pid tương ứng trong danh sách passages.
- Nhận diện các biến thể của câu từ chối (abstained).
"""

from __future__ import annotations

import re
from typing import Any

from viqa.text import normalize_for_match

# Regex tìm ký hiệu trích dẫn dạng [1], [2], ...
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

# Regex nhận diện tiền tố thừa ở đầu câu trả lời
_PREFIX_PATTERN = re.compile(
    r"^(?:trả\s*lời\s*:|đáp\s*án\s*:|câu\s*trả\s*lời\s*:|answer\s*:)\s*",
    flags=re.IGNORECASE,
)

# Các pattern dừng cắt chuỗi khi LLM lặp lại prompt hoặc tiếp tục tự bịa
_STOP_PATTERNS = [
    re.compile(r"\n\s*(?:câu\s*hỏi|tài\s*liệu|question|document|ngữ\s*cảnh)\s*:", re.IGNORECASE),
    re.compile(r"\n\s*\[\d+\]"),  # Lặp lại danh sách tài liệu
    re.compile(r"\n\s*\n"),       # Dòng trống đôi
]

# Các cụm từ khóa chuẩn hóa thể hiện sự từ chối trả lời do thiếu thông tin
_REFUSAL_PHRASES = (
    "không tìm thấy thông tin",
    "không có thông tin",
    "không có câu trả lời",
    "không tìm thấy câu trả lời",
    "không được đề cập",
    "không đề cập",
    "tài liệu không chứa",
    "không chứa thông tin",
    "không đủ thông tin",
    "chưa đủ thông tin",
    "tôi không biết",
    "chưa tìm thấy thông tin",
    "không thể trả lời",
    "không thể xác định",
)


def clean_raw_output(raw: str) -> str:
    """Loại bỏ tiền tố thừa và cắt bỏ phần mô hình lặp lại prompt."""
    if not raw:
        return ""

    text = raw.strip()

    # Cắt bỏ phần lặp lại khi gặp các chuỗi dừng
    for pattern in _STOP_PATTERNS:
        match = pattern.search(text)
        if match:
            text = text[: match.start()].strip()

    # Loại bỏ tiền tố "Trả lời:", "Đáp án:", v.v.
    text = _PREFIX_PATTERN.sub("", text).strip()

    # Lấy dòng đầu tiên nếu dòng sau là dòng trống hoặc lặp
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if lines:
        text = lines[0]
    else:
        text = ""

    return text


def extract_citations(
    text: str, passages: list[dict[str, Any] | Any] | None = None
) -> tuple[str, list[str]]:
    """Trích xuất trích dẫn [i], ánh xạ sang pid và loại bỏ [i] khỏi câu trả lời.

    Args:
        text: Văn bản câu trả lời chứa trích dẫn [i].
        passages: Danh sách các đoạn văn bản (1-indexed theo [1]..[k]).
            Mỗi đoạn có thể là dict có 'pid', object có thuộc tính 'pid', hoặc chuỗi.

    Returns:
        tuple gồm (answer_text_sạch, danh_sách_pid_được_trích_dẫn).
    """
    if not text:
        return "", []

    num_passages = len(passages) if passages else 0
    raw_indices = _CITATION_PATTERN.findall(text)

    cited_pids: list[str] = []
    seen_pids: set[str] = set()

    for idx_str in raw_indices:
        idx = int(idx_str)
        # Chỉ xét chỉ số hợp lệ trong khoảng 1..num_passages
        if 1 <= idx <= num_passages and passages is not None:
            p = passages[idx - 1]
            if isinstance(p, dict):
                pid = str(p.get("pid") or p.get("id") or f"doc_{idx}")
            elif hasattr(p, "pid"):
                pid = str(getattr(p, "pid"))
            else:
                pid = f"doc_{idx}"

            if pid not in seen_pids:
                seen_pids.add(pid)
                cited_pids.append(pid)

    # Loại bỏ ký hiệu [i] khỏi câu trả lời
    clean_text = _CITATION_PATTERN.sub("", text)

    # Làm sạch dấu câu thừa ở đầu và cuối (dấu chấm, phẩy, ngoặc kép, khoảng trắng)
    clean_text = clean_text.strip(" \t\n\r.,;:!?'\"“”‘’()[]{}")

    return clean_text, cited_pids


def is_refusal(text: str) -> bool:
    """Kiểm tra câu trả lời có phải là từ chối trả lời (abstained) hay không."""
    if not text or not text.strip():
        return True

    normalized = normalize_for_match(text)
    for phrase in _REFUSAL_PHRASES:
        if phrase in normalized:
            return True

    return False


def parse_output(
    raw: str, passages: list[dict[str, Any] | Any] | None = None
) -> dict[str, Any]:
    """Hậu xử lý đầu ra thô của LLM thành cấu trúc chuẩn.

    Args:
        raw: Chuỗi văn bản thô sinh ra từ LLM.
        passages: Danh sách các đoạn văn bản đưa vào prompt.

    Returns:
        dict gồm:
            - answer: Câu trả lời đã làm sạch (hoặc "" nếu từ chối).
            - abstained: True nếu là câu từ chối trả lời.
            - cited_pids: Danh sách các pid được trích dẫn hợp lệ.
    """
    cleaned = clean_raw_output(raw)
    answer_text, cited_pids = extract_citations(cleaned, passages)

    if is_refusal(answer_text):
        return {
            "answer": "",
            "abstained": True,
            "cited_pids": cited_pids,
        }

    return {
        "answer": answer_text,
        "abstained": False,
        "cited_pids": cited_pids,
    }
