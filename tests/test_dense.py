from __future__ import annotations

import numpy as np
import pytest

from viqa.retrieval.dense import DenseRetriever


class FakeEncoder:
    def encode(self, texts: list[str], **_: object) -> np.ndarray:
        vectors = []
        for text in texts:
            vectors.append(
                [
                    float("hà nội" in text),
                    float("đà nẵng" in text),
                    1.0,
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


def test_dense_build_search_and_save(tiny_corpus: list[dict[str, str]], tmp_path) -> None:
    pytest.importorskip("faiss")
    retriever = DenseRetriever(model_name="fake", encoder=FakeEncoder())
    retriever.build(tiny_corpus)
    hits = retriever.search("hà nội", k=10)
    assert hits[0].pid == "p1"
    assert len(hits) == len(tiny_corpus)
    retriever.save(tmp_path / "dense")
    assert (tmp_path / "dense" / "index.faiss").is_file()
    assert (tmp_path / "dense" / "pids.json").is_file()
