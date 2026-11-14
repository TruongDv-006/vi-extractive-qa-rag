"""BM25 tự cài đặt bằng inverted index và IDF kiểu Lucene."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from viqa.text.tokenize import tokenize_for_bm25

from .base import Hit, Retriever


class BM25Retriever(Retriever):
    """BM25 xác định, ổn định tie-break theo pid."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: str = "syllable",
        stopwords: bool = False,
    ) -> None:
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 phải dương và b phải nằm trong [0, 1]")
        self.k1, self.b, self.tokenizer, self.stopwords = k1, b, tokenizer, stopwords
        self.passages: dict[str, dict[str, Any]] = {}
        self.postings: dict[str, dict[str, int]] = {}
        self.doc_lengths: dict[str, int] = {}
        self.avgdl = 0.0

    def build(self, passages: list[dict[str, Any]]) -> None:
        """Xây inverted index từ các passage có `pid` và `text`."""
        self.passages = {}
        postings: defaultdict[str, dict[str, int]] = defaultdict(dict)
        self.doc_lengths = {}
        for passage in passages:
            pid = passage["pid"]
            if pid in self.passages:
                raise ValueError(f"pid trùng trong BM25: {pid}")
            tokens = tokenize_for_bm25(
                passage["text"], mode=self.tokenizer, stopwords=self.stopwords
            )
            self.passages[pid] = dict(passage)
            self.doc_lengths[pid] = len(tokens)
            for term, frequency in Counter(tokens).items():
                postings[term][pid] = frequency
        self.postings = dict(postings)
        self.avgdl = (
            sum(self.doc_lengths.values()) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )

    def _idf(self, term: str) -> float:
        document_frequency = len(self.postings.get(term, {}))
        total = len(self.passages)
        return math.log(1.0 + (total - document_frequency + 0.5) / (document_frequency + 0.5))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Chấm top-k bằng công thức BM25/Lucene; query rỗng trả danh sách rỗng."""
        if k <= 0 or not self.passages:
            return []
        scores: defaultdict[str, float] = defaultdict(float)
        query_terms = dict.fromkeys(
            tokenize_for_bm25(query, mode=self.tokenizer, stopwords=self.stopwords)
        )
        for term in query_terms:
            for pid, frequency in self.postings.get(term, {}).items():
                norm = 1 - self.b + self.b * self.doc_lengths[pid] / self.avgdl if self.avgdl else 1
                scores[pid] += (
                    self._idf(term) * frequency * (self.k1 + 1) / (frequency + self.k1 * norm)
                )
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [
            Hit(pid=pid, score=float(score), rank=index + 1)
            for index, (pid, score) in enumerate(ordered)
        ]

    def save(self, directory: str | Path) -> None:
        """Lưu index nhỏ dạng JSON để dễ kiểm tra và tái lập."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "tokenizer": self.tokenizer,
            "stopwords": self.stopwords,
            "passages": list(self.passages.values()),
        }
        (target / "bm25.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> BM25Retriever:
        """Nạp lại index do `save` tạo."""
        payload = json.loads((Path(directory) / "bm25.json").read_text(encoding="utf-8"))
        instance = cls(
            k1=payload["k1"],
            b=payload["b"],
            tokenizer=payload["tokenizer"],
            stopwords=payload.get("stopwords", False),
        )
        instance.build(payload["passages"])
        return instance
