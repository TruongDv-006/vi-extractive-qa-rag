"""Đánh giá index BM25 và ghi run/metric theo schema dự án."""

from __future__ import annotations

import argparse
import time
from datetime import date

from viqa.common.config import add_common_args, load_config
from viqa.common.io import read_jsonl, write_json, write_jsonl
from viqa.common.paths import resolve
from viqa.evaluation.retrieval_metrics import evaluate
from viqa.retrieval.factory import build_retriever


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(cfg)
        return
    corpus = read_jsonl(resolve(cfg["corpus"]))
    qrels_path = cfg.get("qrels_test", cfg["qrels"]) if args.split == "test" else cfg["qrels"]
    qrels = read_jsonl(resolve(qrels_path))
    cfg["index_dir"] = str(resolve(cfg["index_dir"]))
    retriever = build_retriever(cfg)
    name = cfg["retriever"].get("name", "bm25")
    run = []
    for qrel in qrels:
        started = time.perf_counter()
        hits = retriever.search(qrel["question"], k=args.k)
        run.append(
            {
                "qid": qrel["qid"],
                "hits": [hit.__dict__ for hit in hits],
                "retriever": name,
                "latency_ms": (time.perf_counter() - started) * 1000,
            }
        )
    metrics = evaluate(run, qrels, cfg["eval"]["ks"], corpus=corpus)
    exp_id = cfg["exp_id"]
    write_jsonl(run, resolve(f"outputs/retrieval/runs/{exp_id}_{args.split}.jsonl"))
    result = {
        "exp_id": exp_id,
        "module": "retrieval",
        "description": name,
        "owner": "tv2",
        "date": date.today().isoformat(),
        "config_path": args.config,
        "split": args.split,
        "n_examples": len(qrels),
        "hardware": "CPU",
        "metrics": metrics,
    }
    result_name = exp_id if args.split == "val" else f"{exp_id}_{args.split}"
    write_json(result, resolve(f"results/retrieval/{result_name}.json"))
    print(metrics)


if __name__ == "__main__":
    main()
