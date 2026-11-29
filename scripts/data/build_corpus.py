"""Tạo corpus và qrels từ các split ViQuAD JSONL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from viqa.common.config import add_common_args, load_config  # noqa: E402
from viqa.common.io import write_jsonl  # noqa: E402
from viqa.common.paths import resolve  # noqa: E402
from viqa.data.corpus import build_viquad_corpus  # noqa: E402


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    if args.dry_run:
        print(config)
        return
    processed = resolve(config["paths"]["processed_dir"])
    files = [processed / "viquad" / f"{split}.jsonl" for split in args.splits]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError("Thiếu split ViQuAD: " + ", ".join(missing))
    corpus, qrels_by_split = build_viquad_corpus([str(path) for path in files])
    write_jsonl(corpus, processed / "corpus" / "viquad_corpus.jsonl")
    for split, qrels in qrels_by_split.items():
        if split in {"val", "test"}:
            write_jsonl(qrels, processed / "qrels" / f"viquad_{split}.jsonl")
    print(f"Đã ghi {len(corpus)} đoạn vào data/processed/corpus/viquad_corpus.jsonl")


if __name__ == "__main__":
    main()
