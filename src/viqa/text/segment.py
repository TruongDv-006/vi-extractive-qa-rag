"""Lớp bọc lazy cho các backend tách từ tiếng Việt."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=4096)
def segment(text: str, backend: str = "pyvi") -> str:
    """Tách từ và nối âm tiết cùng từ bằng `_`; báo lỗi rõ nếu thiếu backend."""
    if backend == "pyvi":
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize(text)
    if backend == "underthesea":
        from underthesea import word_tokenize

        return word_tokenize(text, format="text")
    if backend == "vncorenlp":
        raise RuntimeError(
            "vncorenlp cần khởi tạo RDRSegmenter ngoài hàm segment; dùng pyvi cho BM25."
        )
    raise ValueError(f"Backend tách từ không hỗ trợ: {backend}")
