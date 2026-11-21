"""Tokenizer xác định cho BM25."""

from __future__ import annotations

from collections.abc import Iterable

from .normalize import normalize_for_match
from .segment import segment


def tokenize_for_bm25(
    text: str,
    mode: str = "syllable",
    stopwords: bool | Iterable[str] = False,
    backend: str = "pyvi",
) -> list[str]:
    """Tách âm tiết hoặc từ đã segment, có thể bỏ stopword."""
    normalized = normalize_for_match(text)
    if mode == "syllable":
        tokens = normalized.split()
    elif mode == "word":
        tokens = segment(normalized, backend=backend).split()
    else:
        raise ValueError("mode phải là 'syllable' hoặc 'word'")
    if stopwords is True:
        return tokens  # Danh sách stopword dự án sẽ bổ sung khi có nguồn đã duyệt.
    if stopwords:
        blocked = set(stopwords)
        return [token for token in tokens if token not in blocked]
    return tokens
