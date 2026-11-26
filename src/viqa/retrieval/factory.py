"""Điểm vào duy nhất để RAG và demo nạp retriever từ config."""

from __future__ import annotations

from typing import Any

from viqa.common.config import load_config
from viqa.common.paths import resolve

from .base import Retriever
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .hybrid import HybridRetriever


def build_retriever(cfg: dict[str, Any]) -> Retriever:
    """Nạp retriever đã index; báo lỗi rõ khi config hoặc index chưa sẵn sàng."""
    kind = cfg["retriever"]["type"]
    if kind == "hybrid":
        hybrid_cfg = cfg["hybrid"]
        components = [
            build_retriever(load_config(resolve(path))) for path in hybrid_cfg["components"]
        ]
        return HybridRetriever(
            components=components,
            method=hybrid_cfg["method"],
            rrf_k=hybrid_cfg.get("rrf_k", 60),
            alpha=hybrid_cfg.get("alpha", 0.5),
            candidates=hybrid_cfg.get("candidates", 100),
        )
    index_dir = resolve(cfg["index_dir"])
    if not index_dir.exists():
        raise FileNotFoundError(
            f"Chưa có index tại {index_dir}; hãy chạy scripts/retrieval/build_index.py"
        )
    if kind == "bm25":
        return BM25Retriever.load(index_dir)
    if kind == "dense":
        return DenseRetriever.load(index_dir)
    raise ValueError(f"Retriever chưa được hỗ trợ: {kind}")
