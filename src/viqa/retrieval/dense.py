"""Dense retrieval với sentence-transformers và FAISS cosine/IP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from viqa.text.segment import segment

from .base import Hit, Retriever


class DenseRetriever(Retriever):
    """Bi-encoder chuẩn hóa L2, lưu FAISS index cùng pid và metadata."""

    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        passage_prefix: str = "",
        max_length: int = 512,
        batch_size: int = 64,
        segment_input: bool = False,
        fp16: bool = False,
        encoder: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.max_length = max_length
        self.batch_size = batch_size
        self.segment_input = segment_input
        self.fp16 = fp16
        self.encoder = encoder
        self.index: Any | None = None
        self.pids: list[str] = []

    def _encoder(self) -> Any:
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(self.model_name)
            self.encoder.max_seq_length = self.max_length
        return self.encoder

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        prepared = [segment(text) for text in texts] if self.segment_input else texts
        vectors = self._encoder().encode(
            [prefix + text for text in prepared],
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def build(self, passages: list[dict[str, Any]]) -> None:
        import faiss

        self.pids = [passage["pid"] for passage in passages]
        if len(self.pids) != len(set(self.pids)):
            raise ValueError("pid trùng trong dense index")
        vectors = self._encode([passage["text"] for passage in passages], self.passage_prefix)
        if not len(vectors):
            raise ValueError("Không thể dựng dense index rỗng")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if k <= 0 or self.index is None or not self.pids:
            return []
        limit = min(k, len(self.pids))
        scores, indices = self.index.search(self._encode([query], self.query_prefix), limit)
        hits = [
            Hit(pid=self.pids[index], score=float(score), rank=rank + 1)
            for rank, (score, index) in enumerate(zip(scores[0], indices[0], strict=True))
            if index >= 0
        ]
        ordered = sorted(hits, key=lambda hit: (-hit.score, hit.pid))
        return [
            Hit(pid=hit.pid, score=hit.score, rank=rank + 1)
            for rank, hit in enumerate(ordered)
        ]

    def save(self, directory: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("Chưa có dense index để lưu")
        import faiss

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target / "index.faiss"))
        (target / "pids.json").write_text(
            json.dumps(self.pids, ensure_ascii=False), encoding="utf-8"
        )
        metadata = {
            "model_name": self.model_name,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "segment_input": self.segment_input,
            "fp16": self.fp16,
            "n_passages": len(self.pids),
        }
        (target / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> DenseRetriever:
        import faiss

        source = Path(directory)
        metadata = json.loads((source / "meta.json").read_text(encoding="utf-8"))
        retriever = cls(
            model_name=metadata["model_name"],
            query_prefix=metadata["query_prefix"],
            passage_prefix=metadata["passage_prefix"],
            max_length=metadata["max_length"],
            batch_size=metadata["batch_size"],
            segment_input=metadata["segment_input"],
            fp16=metadata["fp16"],
        )
        retriever.index = faiss.read_index(str(source / "index.faiss"))
        retriever.pids = json.loads((source / "pids.json").read_text(encoding="utf-8"))
        return retriever
