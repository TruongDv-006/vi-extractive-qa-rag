"""BM25 grid bằng NumPy và fusion replay từ run đã có, không cần GPU."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from typing import Any

import numpy as np

from viqa.evaluation.retrieval_analysis import RankingStats
from viqa.text.stopwords import DEFAULT_STOPWORDS
from viqa.text.tokenize import tokenize_for_bm25

from .base import Hit, Retriever
from .hybrid import HybridRetriever


class BM25Grid:
    """Tính nhiều k1/b trên cùng postings; công thức và tie-break như BM25Retriever."""

    def __init__(
        self,
        pids: list[str],
        tokens: list[list[str]],
        parameters: list[tuple[float, float]],
        stopwords: bool,
    ) -> None:
        if pids != sorted(pids) or len(set(pids)) != len(pids):
            raise ValueError("pids cần duy nhất và sắp xếp để tie-break ổn định")
        if len(pids) != len(tokens) or not pids or not parameters:
            raise ValueError("Corpus/parameter rỗng hoặc token không khớp PID")
        if any(k1 <= 0 or not 0 <= b <= 1 for k1, b in parameters):
            raise ValueError("k1/b không hợp lệ")
        self.pids, self.parameters, self.stopwords = pids, parameters, stopwords
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for index, words in enumerate(tokens):
            filtered = [w for w in words if w not in DEFAULT_STOPWORDS] if stopwords else words
            lengths.append(len(filtered))
            for term, frequency in Counter(filtered).items():
                postings[term].append((index, frequency))
        self.postings = {
            term: (
                np.array([p[0] for p in values]),
                np.array([p[1] for p in values], dtype=np.float64),
            )
            for term, values in postings.items()
        }
        self.k1 = np.array([p[0] for p in parameters])[:, None]
        b = np.array([p[1] for p in parameters])[:, None]
        lengths_array = np.array(lengths, dtype=np.float64)
        average = lengths_array.mean()
        self.norm = self.k1 * (1 - b + b * lengths_array / average) if average else self.k1 * 0

    def search(self, query_tokens: list[str], k: int = 100) -> list[list[Hit]]:
        """Chỉ giữ top-k mỗi grid, không tạo ma trận toàn bộ câu hỏi × corpus."""
        scores = np.zeros((len(self.parameters), len(self.pids)), dtype=np.float64)
        touched = np.zeros(len(self.pids), dtype=bool)
        for term in dict.fromkeys(query_tokens):
            if self.stopwords and term in DEFAULT_STOPWORDS:
                continue
            if term not in self.postings:
                continue
            indices, frequency = self.postings[term]
            touched[indices] = True
            idf = math.log(1 + (len(self.pids) - len(indices) + 0.5) / (len(indices) + 0.5))
            scores[:, indices] += (
                idf * frequency * (self.k1 + 1) / (frequency + self.norm[:, indices])
            )
        indices = np.flatnonzero(touched)
        result = []
        for row in scores:
            values = row[indices]
            selected = indices
            if len(values) > k > 0:
                threshold = np.partition(values, -k)[-k]
                selected = indices[values >= threshold]
            ordered = selected[np.argsort(-row[selected], kind="stable")][: max(0, k)]
            result.append(
                [Hit(self.pids[i], float(row[i]), rank) for rank, i in enumerate(ordered, 1)]
            )
        return result


class CachedRetriever(Retriever):
    """Component tại một truy vấn, dùng nguyên fusion production để tránh lệch công thức."""

    def __init__(self) -> None:
        self.hits: list[Hit] = []

    def build(self, passages: list[dict[str, Any]]) -> None:
        raise RuntimeError("CachedRetriever không build index")

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return self.hits[:k]


def bm25_sweep(
    corpus: list[dict[str, Any]],
    qrels: list[dict[str, Any]],
    k1_values: list[float],
    b_values: list[float],
    tokenizer: str = "word",
) -> list[dict[str, Any]]:
    """Chạy 2 × k1 × b trên val do orchestrator kiểm tra, tái sử dụng token."""
    ordered = sorted(corpus, key=lambda p: p["pid"])
    tokens = [tokenize_for_bm25(p["text"], mode=tokenizer) for p in ordered]
    query_tokens = [tokenize_for_bm25(q["question"], mode=tokenizer) for q in qrels]
    parameters = [(k1, b) for k1 in k1_values for b in b_values]
    trials = []
    for stopwords in [False, True]:
        started = time.perf_counter()
        grid = BM25Grid([p["pid"] for p in ordered], tokens, parameters, stopwords)
        stats = [RankingStats() for _ in parameters]
        for count, (question, words) in enumerate(zip(qrels, query_tokens, strict=True), 1):
            hits = grid.search(words)
            for accumulator, ranked in zip(stats, hits, strict=True):
                accumulator.add([h.pid for h in ranked], set(question["pids"]))
            if count % 500 == 0:
                print(f"BM25 stopwords={stopwords}: {count}/{len(qrels)}", flush=True)
        elapsed = time.perf_counter() - started
        trials.extend(
            {
                "split": "val",
                "parameters": {"k1": k1, "b": b, "stopwords": stopwords, "tokenizer": tokenizer},
                "metrics": accumulator.metrics(),
                "shared_grid_wall_seconds": elapsed,
            }
            for (k1, b), accumulator in zip(parameters, stats, strict=True)
        )
    return trials


def fusion_sweep(
    qrels: list[dict[str, Any]],
    bm25: Iterator[dict[str, Any]],
    dense: Iterator[dict[str, Any]],
    rrf_values: list[int],
    alphas: list[float],
    candidates: list[int],
) -> list[dict[str, Any]]:
    """Replay top-N, N phải nằm trong cache thật; không suy diễn candidate bị thiếu."""
    if not candidates or any(n <= 0 or n > 100 for n in candidates):
        raise ValueError("Số ứng viên phải trong [1, 100] của cache tuần 2")
    components = [CachedRetriever(), CachedRetriever()]
    trials = []
    for n in candidates:
        trials.extend({"method": "rrf", "rrf_k": value, "candidates": n} for value in rrf_values)
        trials.extend({"method": "weighted", "alpha": value, "candidates": n} for value in alphas)
    retrievers = [HybridRetriever(components, **trial) for trial in trials]
    stats = [RankingStats() for _ in trials]
    for count, (question, sparse_row, dense_row) in enumerate(
        zip(qrels, bm25, dense, strict=True), 1
    ):
        if not question["qid"] == sparse_row["qid"] == dense_row["qid"]:
            raise ValueError("Run cache không cùng thứ tự qrels val")
        for component, row in zip(components, [sparse_row, dense_row], strict=True):
            if len(row["hits"]) > 100:
                raise ValueError("Cache không đúng top-100 đã khai báo")
            component.hits = [Hit(h["pid"], h["score"], h["rank"]) for h in row["hits"]]
        for retriever, accumulator in zip(retrievers, stats, strict=True):
            accumulator.add(
                [h.pid for h in retriever.search(question["question"], 100)], set(question["pids"])
            )
        if count % 500 == 0:
            print(f"Fusion replay: {count}/{len(qrels)}", flush=True)
    return [
        {"split": "val", "parameters": trial, "metrics": accumulator.metrics()}
        for trial, accumulator in zip(trials, stats, strict=True)
    ]
