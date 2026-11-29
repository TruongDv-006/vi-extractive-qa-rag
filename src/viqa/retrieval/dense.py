"""Dense retrieval với sentence-transformers và FAISS cosine/IP."""

from __future__ import annotations

import gc
import hashlib
import json
import time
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
        batch_size: int = 4,
        segment_input: bool = False,
        fp16: bool = False,
        encoder: Any | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size phải dương")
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
        self.last_timing: dict[str, float] = {}

    def _encoder(self) -> Any:
        if self.encoder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
            if self.fp16 and device == "cuda":
                kwargs["torch_dtype"] = torch.float16
            # Nạp trọng số ở CPU đúng dtype trước, tránh bản float32 tạm trên GPU.
            self.encoder = SentenceTransformer(self.model_name, device="cpu", model_kwargs=kwargs)
            self.encoder.max_seq_length = self.max_length
            self.encoder.to(device)
        return self.encoder

    def _try_encode(self, texts: list[str]) -> np.ndarray | None:
        """Trả None khi CUDA OOM; thoát frame để giải phóng tensor trước retry."""
        import torch

        try:
            with torch.inference_mode():
                return self._encoder().encode(
                    texts,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        except torch.cuda.OutOfMemoryError:
            return None

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        import torch

        batches = []
        start = 0
        while start < len(texts):
            batch = texts[start : start + self.batch_size]
            prepared = [segment(text) for text in batch] if self.segment_input else batch
            vectors = self._try_encode([prefix + text for text in prepared])
            if vectors is None:
                gc.collect()
                torch.cuda.empty_cache()
                if self.batch_size == 1:
                    raise torch.cuda.OutOfMemoryError(
                        "OOM ngay cả batch=1. Dừng tiến trình khác trên GPU "
                        "rồi chạy tiếp checkpoint."
                    )
                self.batch_size = max(1, self.batch_size // 2)
                print(f"CUDA OOM: giảm batch xuống {self.batch_size}, thử lại", flush=True)
                continue
            vectors = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            batches.append(vectors / np.maximum(norms, 1e-12))
            start += len(batch)
        return np.concatenate(batches)

    def build(self, passages: list[dict[str, Any]]) -> None:
        import faiss

        self.pids = [passage["pid"] for passage in passages]
        if len(self.pids) != len(set(self.pids)):
            raise ValueError("pid trùng trong dense index")
        if not passages:
            raise ValueError("Không thể dựng dense index rỗng")
        self.index = None
        for start in range(0, len(passages), 64):
            vectors = self._encode(
                [p["text"] for p in passages[start : start + 64]], self.passage_prefix
            )
            if self.index is None:
                self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def build_and_save(self, passages: list[dict[str, Any]], directory: str | Path) -> None:
        """Checkpoint FAISS mỗi 64 passage; chỉ resume cùng corpus và encoder."""
        import faiss

        if not passages:
            raise ValueError("Không thể dựng dense index rỗng")
        self.pids = [p["pid"] for p in passages]
        if len(set(self.pids)) != len(self.pids):
            raise ValueError("pid trùng trong dense index")
        identity = {
            "model": self.model_name,
            "max_length": self.max_length,
            "fp16": self.fp16,
            "passage_prefix": self.passage_prefix,
            "query_prefix": self.query_prefix,
            "segment_input": self.segment_input,
            "passages": [(p["pid"], p["text"]) for p in passages],
        }
        signature = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        ready = target / "complete.json"
        if ready.exists() and json.loads(ready.read_text())["signature"] == signature:
            loaded = self.load(target)
            if loaded.index.ntotal == len(passages) and loaded.pids == self.pids:
                self.index = loaded.index
                print(f"Dùng index đã hoàn tất: {target}", flush=True)
                return
        state = target / "resume.json"
        partial = target / "partial.faiss"
        previous = json.loads(state.read_text()) if state.exists() else {}
        if previous.get("signature") == signature and partial.exists():
            self.index = faiss.read_index(str(partial))
        else:
            self.index = None
            partial.unlink(missing_ok=True)
            state.write_text(json.dumps({"signature": signature}), encoding="utf-8")
        start = self.index.ntotal if self.index is not None else 0
        if start > len(passages):
            raise ValueError("Checkpoint vượt số passage của corpus")
        print(f"Dense checkpoint: {start}/{len(passages)} đoạn", flush=True)
        for offset in range(start, len(passages), 64):
            vectors = self._encode(
                [p["text"] for p in passages[offset : offset + 64]], self.passage_prefix
            )
            if self.index is None:
                self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            temporary = target / "partial.tmp.faiss"
            faiss.write_index(self.index, str(temporary))
            temporary.replace(partial)
            print(f"Dense checkpoint: {self.index.ntotal}/{len(passages)} đoạn", flush=True)
        self.save(target)
        ready.write_text(json.dumps({"signature": signature}), encoding="utf-8")
        partial.unlink(missing_ok=True)
        state.unlink(missing_ok=True)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if k <= 0 or self.index is None or not self.pids:
            return []
        limit = min(k, len(self.pids))
        started = time.perf_counter()
        vectors = self._encode([query], self.query_prefix)
        encoded = time.perf_counter()
        scores, indices = self.index.search(vectors, limit)
        self.last_timing = {
            "encode_ms": (encoded - started) * 1000,
            "search_ms": (time.perf_counter() - encoded) * 1000,
        }
        hits = [
            Hit(pid=self.pids[index], score=float(score), rank=rank + 1)
            for rank, (score, index) in enumerate(zip(scores[0], indices[0], strict=True))
            if index >= 0
        ]
        ordered = sorted(hits, key=lambda hit: (-hit.score, hit.pid))
        return [
            Hit(pid=hit.pid, score=hit.score, rank=rank + 1) for rank, hit in enumerate(ordered)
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
