"""Thống kê hạng, đường cong và metric theo Điều, không nạp model."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np


class RankingStats:
    """Tích lũy Hit/Recall@k theo định nghĩa tìm thấy ít nhất một gold PID."""

    def __init__(self, max_k: int = 100) -> None:
        self.max_k = max_k
        self.found = np.zeros(max_k, dtype=np.int64)
        self.n = 0
        self.rr = 0.0
        self.ndcg = 0.0

    def add(self, ranked: list[str], gold: set[str]) -> None:
        """Nhận một truy vấn; caller quyết định loại NoAns khỏi mẫu số hay giữ."""
        if len(set(ranked)) != len(ranked):
            raise ValueError("Danh sách hạng có PID/Điều trùng")
        self.n += 1
        positions = [i for i, pid in enumerate(ranked[: self.max_k]) if pid in gold]
        if positions:
            self.found[positions[0] :] += 1
            if positions[0] < 10:
                self.rr += 1.0 / (positions[0] + 1)
        dcg = sum(1.0 / math.log2(i + 2) for i in positions if i < 10)
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), 10)))
        self.ndcg += dcg / ideal if ideal else 0.0

    def metrics(self, ks: Iterable[int] = (1, 5, 10, 20, 100)) -> dict[str, float | int]:
        """Trả phần trăm; không báo độ trễ giả cho replay cache."""
        result: dict[str, float | int] = {"n_examples": self.n}
        for k in ks:
            if not 1 <= k <= self.max_k:
                raise ValueError("k nằm ngoài đường cong đã tích lũy")
            result[f"recall@{k}"] = (
                round(float(100 * self.found[k - 1] / self.n), 2) if self.n else 0.0
            )
        result["mrr@10"] = round(100 * self.rr / self.n, 2) if self.n else 0.0
        result["ndcg@10"] = round(100 * self.ndcg / self.n, 2) if self.n else 0.0
        return result


def best_trial(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Chỉ chọn trên val, ưu tiên Recall@10 rồi MRR@10, tie giữ thứ tự cố định."""
    if not trials or any(row.get("split") != "val" for row in trials):
        raise ValueError("Ablation chỉ chọn cấu hình trên val")
    return max(trials, key=lambda row: (row["metrics"]["recall@10"], row["metrics"]["mrr@10"]))


def assert_disjoint_queries(validation: list[dict[str, Any]], test: list[dict[str, Any]]) -> None:
    """Không chỉ tin tên split: từ chối test qid hoặc qid lặp trong tập sweep."""
    ids = [q["qid"] for q in validation]
    if not ids or len(ids) != len(set(ids)) or set(ids) & {q["qid"] for q in test}:
        raise ValueError("Val rỗng, trùng qid hoặc có test qid; không chạy ablation")


def article_key(passage: dict[str, Any]) -> str:
    """Khóa gồm văn bản và số Điều để không ghép hai tài liệu cùng số Điều."""
    return f"{passage['doc_id']}:dieu-{passage['meta']['article_number']}"


def evaluate_articles(
    run: Iterable[dict[str, Any]],
    qrels: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
) -> dict[str, Any]:
    """Xếp theo Điều duy nhất; NoAns không có gold được tách khỏi mẫu số retrieval."""
    by_pid = {p["pid"]: article_key(p) for p in corpus}
    by_qid = {q["qid"]: q for q in qrels}
    stats = RankingStats()
    seen: set[str] = set()
    noans = 0
    for row in run:
        if row["qid"] in seen or row["qid"] not in by_qid:
            raise ValueError("qid của run trùng hoặc không có trong qrels")
        seen.add(row["qid"])
        gold = by_qid[row["qid"]]
        if not gold["answerable"]:
            if gold["pids"]:
                raise ValueError("NoAns quy chế không được có gold PID")
            noans += 1
            continue
        if not gold["pids"]:
            raise ValueError("Câu có đáp án bị thiếu gold PID")
        ranked = list(dict.fromkeys(by_pid[h["pid"]] for h in row["hits"]))
        stats.add(ranked, {by_pid[p] for p in gold["pids"]})
    if seen != set(by_qid):
        raise ValueError("run và qrels không cùng tập qid")
    return {
        "ranking_unit": "unique_document_article",
        "denominator": "answerable_only",
        "n_total": len(qrels),
        "n_unanswerable_excluded": noans,
        "metrics": stats.metrics(),
    }
