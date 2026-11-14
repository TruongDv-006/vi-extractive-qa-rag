"""Dựng index BM25 từ corpus theo config."""

from __future__ import annotations

import argparse

from viqa.common.config import add_common_args, load_config
from viqa.common.io import read_jsonl
from viqa.common.paths import resolve
from viqa.retrieval.bm25 import BM25Retriever


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(cfg)
        return
    if cfg["retriever"]["type"] != "bm25":
        raise ValueError("T1 chỉ hỗ trợ retriever.type=bm25")
    corpus = read_jsonl(resolve(cfg["corpus"]))
    retriever = BM25Retriever(**cfg["bm25"])
    retriever.build(corpus)
    retriever.save(resolve(cfg["index_dir"]))
    print(f"Đã index {len(corpus)} đoạn; avgdl={retriever.avgdl:.2f}")


if __name__ == "__main__":
    main()
