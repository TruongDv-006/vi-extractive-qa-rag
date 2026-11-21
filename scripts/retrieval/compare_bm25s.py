"""Đối chiếu BM25 tự cài với bm25s dùng cùng công thức điểm (E2.3)."""

from __future__ import annotations

import argparse
from datetime import date

import bm25s
import numpy as np

from viqa.common.config import add_common_args, load_config
from viqa.common.io import read_jsonl, write_json
from viqa.common.paths import resolve
from viqa.evaluation.retrieval_metrics import evaluate
from viqa.retrieval.bm25 import BM25Retriever
from viqa.text.tokenize import tokenize_for_bm25


def _rank_scores(scores: np.ndarray, pids: list[str], k: int) -> list[tuple[str, float]]:
    ranked = [(pids[index], float(score)) for index, score in enumerate(scores) if score > 0]
    return sorted(ranked, key=lambda item: (-item[1], item[0]))[:k]


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(cfg)
        return

    corpus = read_jsonl(resolve(cfg["corpus"]))
    qrels_path = cfg.get("qrels_test", cfg["qrels"]) if args.split == "test" else cfg["qrels"]
    qrels = read_jsonl(resolve(qrels_path))
    params = cfg["bm25"]
    pids = [passage["pid"] for passage in corpus]
    corpus_tokens = [
        tokenize_for_bm25(passage["text"], mode=params["tokenizer"], stopwords=params["stopwords"])
        for passage in corpus
    ]
    library = bm25s.BM25(k1=params["k1"], b=params["b"], method="atire", idf_method="lucene")
    library.index(corpus_tokens, show_progress=False)

    custom = BM25Retriever(**params)
    custom.build(corpus)
    run = []
    exact_matches = 0
    overlap_total = 0.0
    max_score_difference = 0.0
    for qrel in qrels:
        query_tokens = list(
            dict.fromkeys(
                tokenize_for_bm25(
                    qrel["question"],
                    mode=params["tokenizer"],
                    stopwords=params["stopwords"],
                )
            )
        )
        library_ranked = _rank_scores(
            library.get_scores(query_tokens), pids, k=max(cfg["eval"]["ks"])
        )
        custom_hits = custom.search(qrel["question"], k=10)
        custom_pids = [hit.pid for hit in custom_hits]
        library_top10 = library_ranked[:10]
        library_pids = [pid for pid, _ in library_top10]
        exact_matches += custom_pids == library_pids
        overlap_total += len(set(custom_pids) & set(library_pids)) / max(len(custom_pids), 1)
        library_scores = dict(library_top10)
        for hit in custom_hits:
            if hit.pid in library_scores:
                max_score_difference = max(
                    max_score_difference, abs(hit.score - library_scores[hit.pid])
                )
        run.append(
            {
                "qid": qrel["qid"],
                "hits": [
                    {"pid": pid, "score": score, "rank": rank + 1}
                    for rank, (pid, score) in enumerate(library_ranked)
                ],
                "retriever": "bm25s_atire_lucene",
                "latency_ms": 0.0,
            }
        )

    metrics = evaluate(run, qrels, cfg["eval"]["ks"], corpus=corpus)
    metrics.update(
        {
            "top10_exact_match_rate": round(100 * exact_matches / len(qrels), 2),
            "top10_overlap_rate": round(100 * overlap_total / len(qrels), 2),
            "max_abs_score_diff": round(max_score_difference, 8),
        }
    )
    result = {
        "exp_id": "E2.3",
        "module": "retrieval",
        "description": "bm25s (ATIRE TF + Lucene IDF), compared with custom BM25",
        "owner": "tv2",
        "date": date.today().isoformat(),
        "config_path": args.config,
        "split": args.split,
        "n_examples": len(qrels),
        "hardware": "CPU",
        "metrics": metrics,
    }
    result_name = "E2.3" if args.split == "val" else "E2.3_test"
    write_json(result, resolve(f"results/retrieval/{result_name}.json"))
    print(metrics)


if __name__ == "__main__":
    main()
