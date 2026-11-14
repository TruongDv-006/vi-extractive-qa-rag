"""Giao diện chung cho các retriever."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Hit:
    """Một passage đã xếp hạng."""

    pid: str
    score: float
    rank: int


class Retriever(ABC):
    """Hợp đồng tối thiểu để RAG và demo không phụ thuộc kiểu index."""

    @abstractmethod
    def build(self, passages: list[dict[str, Any]]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int = 10) -> list[Hit]: ...

    def batch_search(self, queries: list[str], k: int = 10) -> list[list[Hit]]:
        return [self.search(query, k=k) for query in queries]
