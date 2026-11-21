"""Dựng index BM25 hoặc dense từ corpus theo config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from viqa.common.config import add_common_args, load_config
from viqa.common.io import read_jsonl
from viqa.common.paths import resolve
from viqa.retrieval.bm25 import BM25Retriever
from viqa.retrieval.dense import DenseRetriever


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(cfg)
        return
    corpus = read_jsonl(resolve(cfg["corpus"]))
    if cfg["retriever"]["type"] == "bm25":
        retriever = BM25Retriever(**cfg["bm25"])
    elif cfg["retriever"]["type"] == "dense":
        retriever = DenseRetriever(**cfg["dense"])
    else:
        raise ValueError(f"Không hỗ trợ retriever.type={cfg['retriever']['type']!r}")
    retriever.build(corpus)
    retriever.save(resolve(cfg["index_dir"]))
    print(f"Đã index {len(corpus)} đoạn bằng {cfg['retriever']['type']}")


if __name__ == "__main__":
    main()
