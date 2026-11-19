"""Chuẩn hóa Unicode và dấu thanh tiếng Việt."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = re.compile(r"[\u200b-\u200d\ufeff]")
_WHITESPACE = re.compile(r"\s+")
_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_unicode(text: str) -> str:
    """Đưa về NFC, bỏ ký tự ẩn và gộp khoảng trắng mà không hạ chữ."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = _ZERO_WIDTH.sub("", normalized)
    return _WHITESPACE.sub(" ", normalized).strip()


def normalize_tone(text: str) -> str:
    """Thống nhất các tổ hợp dấu thanh phổ biến về dạng hiện đại (hoà → hòa)."""
    normalized = normalize_unicode(text)
    replacements = {
        "oà": "òa",
        "oá": "óa",
        "oả": "ỏa",
        "oã": "õa",
        "oạ": "ọa",
        "Oà": "Òa",
        "Oá": "Óa",
        "Oả": "Ỏa",
        "Oã": "Õa",
        "Oạ": "Ọa",
        "oè": "òe",
        "oé": "óe",
        "oẻ": "ỏe",
        "oẽ": "õe",
        "oẹ": "ọe",
        "uỳ": "ùy",
        "uý": "úy",
        "uỷ": "ủy",
        "uỹ": "ũy",
        "uỵ": "ụy",
        "Uỳ": "Ùy",
        "Uý": "Úy",
        "Uỷ": "Ủy",
        "Uỹ": "Ũy",
        "Uỵ": "Ụy",
    }
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    return normalized


def normalize_for_match(text: str) -> str:
    """Chuẩn hóa mạnh khi so khớp, đánh chỉ mục và tính metric."""
    normalized = normalize_tone(text).lower().replace("_", " ")
    normalized = _PUNCTUATION.sub(" ", normalized)
    return _WHITESPACE.sub(" ", normalized).strip()
