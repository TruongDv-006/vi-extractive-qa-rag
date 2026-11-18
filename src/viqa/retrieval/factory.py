"""Điểm vào duy nhất để RAG và demo nạp retriever từ config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Retriever
from .bm25 import BM25Retriever
from .dense import DenseRetriever


def build_retriever(cfg: dict[str, Any]) -> Retriever:
    """Nạp retriever đã index; báo lỗi rõ khi config hoặc index chưa sẵn sàng."""
    kind = cfg["retriever"]["type"]
    index_dir = Path(cfg["index_dir"])
    if not index_dir.exists():
        raise FileNotFoundError(
            f"Chưa có index tại {index_dir}; hãy chạy scripts/retrieval/build_index.py"
        )
    if kind == "bm25":
        return BM25Retriever.load(index_dir)
    if kind == "dense":
        return DenseRetriever.load(index_dir)
    raise ValueError(f"Retriever chưa được hỗ trợ: {kind}")
