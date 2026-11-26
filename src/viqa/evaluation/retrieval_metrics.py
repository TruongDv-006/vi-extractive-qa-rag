"""Metric retrieval theo giao diện dữ liệu của dự án."""

from __future__ import annotations

import math
from collections.abc import Iterable
from statistics import median
from typing import Any

from viqa.text.normalize import normalize_for_match


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def evaluate(
    run: Iterable[dict[str, Any]],
    qrels: list[dict[str, Any]],
    ks: list[int] | None = None,
    corpus: list[dict[str, Any]] | None = None,
) -> dict[str, float | int]:
    """Tính Recall@k, MRR@10, nDCG@10, answer-recall@k và độ trễ."""
    ks = sorted(set(ks or [1, 5, 10, 20, 100]))
    qrels_by_id = {record["qid"]: record for record in qrels}
    seen: set[str] = set()

    recalls = {k: [] for k in ks}
    answer_recalls = {k: [] for k in ks}
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []
    corpus_texts = {record["pid"]: normalize_for_match(record["text"]) for record in corpus or []}
    for item in run:
        if item["qid"] not in qrels_by_id or item["qid"] in seen:
            raise ValueError("qid của run và qrels phải trùng khớp, không trùng lặp")
        seen.add(item["qid"])
        gold = qrels_by_id[item["qid"]]
        gold_pids = set(gold["pids"])
        ranked_pids = [hit["pid"] for hit in item["hits"]]
        for k in ks:
            found = bool(gold_pids.intersection(ranked_pids[:k]))
            recalls[k].append(float(found))
            answers = [normalize_for_match(answer) for answer in gold.get("answers", [])]
            if answers and corpus is not None:
                retrieved_texts = [corpus_texts.get(pid, "") for pid in ranked_pids[:k]]
                answer_recalls[k].append(
                    float(any(answer in text for answer in answers for text in retrieved_texts))
                )
        top10 = ranked_pids[:10]
        first = next((index + 1 for index, pid in enumerate(top10) if pid in gold_pids), None)
        reciprocal_ranks.append(0.0 if first is None else 1.0 / first)
        dcg = sum(1 / math.log2(index + 2) for index, pid in enumerate(top10) if pid in gold_pids)
        ideal = sum(1 / math.log2(index + 2) for index in range(min(len(gold_pids), 10)))
        ndcgs.append(dcg / ideal if ideal else 0.0)
        latencies.append(float(item.get("latency_ms", 0.0)))

    if seen != set(qrels_by_id):
        raise ValueError("qid của run và qrels phải trùng khớp")
    result: dict[str, float | int] = {"n_examples": len(seen)}
    for k, values in recalls.items():
        result[f"recall@{k}"] = round(100 * sum(values) / len(values), 2) if values else 0.0
    for k, values in answer_recalls.items():
        result[f"answer_recall@{k}"] = round(100 * sum(values) / len(values), 2) if values else 0.0
    result["mrr@10"] = (
        round(100 * sum(reciprocal_ranks) / len(reciprocal_ranks), 2) if reciprocal_ranks else 0.0
    )
    result["ndcg@10"] = round(100 * sum(ndcgs) / len(ndcgs), 2) if ndcgs else 0.0
    result["latency_p50_ms"] = round(median(latencies), 2) if latencies else 0.0
    result["latency_p95_ms"] = round(_percentile(latencies, 0.95), 2)
    return result
