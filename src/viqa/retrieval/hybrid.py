"""Fusion hybrid của nhiều retriever bằng RRF hoặc weighted score."""

from __future__ import annotations

from typing import Any

from .base import Hit, Retriever


class HybridRetriever(Retriever):
    """Kết hợp kết quả nhiều retriever, stable tie-break theo pid."""

    def __init__(
        self,
        components: list[Retriever],
        method: str = "rrf",
        rrf_k: int = 60,
        alpha: float = 0.5,
        candidates: int = 100,
    ) -> None:
        if len(components) < 2:
            raise ValueError("Hybrid cần ít nhất hai retriever")
        if method not in {"rrf", "weighted"}:
            raise ValueError("method phải là 'rrf' hoặc 'weighted'")
        if rrf_k < 0 or not 0 <= alpha <= 1 or candidates <= 0:
            raise ValueError("rrf_k/candidates phải không âm, alpha nằm trong [0, 1]")
        self.components = components
        self.method = method
        self.rrf_k = rrf_k
        self.alpha = alpha
        self.candidates = candidates

    def build(self, passages: list[dict[str, Any]]) -> None:
        raise RuntimeError("Hybrid chỉ ghép các index đã dựng; hãy build từng component trước")

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if k <= 0:
            return []
        component_hits = [component.search(query, self.candidates) for component in self.components]
        if self.method == "rrf":
            scores = self._rrf(component_hits)
        else:
            scores = self._weighted(component_hits)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [
            Hit(pid=pid, score=score, rank=rank + 1) for rank, (pid, score) in enumerate(ordered)
        ]

    def _rrf(self, component_hits: list[list[Hit]]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for hits in component_hits:
            for hit in hits:
                scores[hit.pid] = scores.get(hit.pid, 0.0) + 1 / (self.rrf_k + hit.rank)
        return scores

    def _weighted(self, component_hits: list[list[Hit]]) -> dict[str, float]:
        if len(component_hits) != 2:
            raise ValueError("Weighted fusion T2 hỗ trợ đúng hai component")
        normalized: list[dict[str, float]] = []
        for hits in component_hits:
            raw = {hit.pid: hit.score for hit in hits}
            if not raw:
                normalized.append({})
                continue
            low, high = min(raw.values()), max(raw.values())
            if high == low:
                normalized.append({pid: 1.0 for pid in raw})
            else:
                normalized.append({pid: (score - low) / (high - low) for pid, score in raw.items()})
        all_pids = set(normalized[0]) | set(normalized[1])
        return {
            pid: self.alpha * normalized[1].get(pid, 0.0)
            + (1 - self.alpha) * normalized[0].get(pid, 0.0)
            for pid in all_pids
        }
