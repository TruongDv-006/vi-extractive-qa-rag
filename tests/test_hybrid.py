from viqa.retrieval.base import Hit, Retriever
from viqa.retrieval.hybrid import HybridRetriever


class StaticRetriever(Retriever):
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits

    def build(self, passages):
        return None

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return self.hits[:k]


def test_rrf_ranks_shared_candidate_first() -> None:
    left = StaticRetriever([Hit("p1", 2.0, 1), Hit("p2", 1.0, 2)])
    right = StaticRetriever([Hit("p3", 4.0, 1), Hit("p2", 3.0, 2)])
    hybrid = HybridRetriever([left, right], method="rrf", rrf_k=60)
    assert [hit.pid for hit in hybrid.search("q")] == ["p2", "p1", "p3"]


def test_weighted_handles_equal_scores_and_missing_candidates() -> None:
    left = StaticRetriever([Hit("p1", 1.0, 1), Hit("p2", 1.0, 2)])
    right = StaticRetriever([Hit("p2", 2.0, 1), Hit("p3", 1.0, 2)])
    hybrid = HybridRetriever([left, right], method="weighted", alpha=0.5)
    hits = hybrid.search("q")
    assert [hit.pid for hit in hits] == ["p2", "p1", "p3"]
