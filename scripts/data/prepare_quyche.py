"""Tạo corpus và qrels quy chế từ PDF/DOCX cùng bộ câu hỏi gán tay."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from viqa.common.config import add_common_args, load_config  # noqa: E402
from viqa.common.io import (  # noqa: E402
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from viqa.common.paths import resolve  # noqa: E402
from viqa.data.chunking import chunk_by_structure  # noqa: E402
from viqa.data.quyche import extract_text, parse_structure  # noqa: E402
from viqa.data.quyche_qa import (  # noqa: E402
    audit_questions,
    build_qrels,
    questions_fingerprint,
    validate_questions,
)


def _document_id(filename: str) -> str:
    return Path(filename).stem.lower().replace("_", "-")


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    if args.dry_run:
        print(config)
        return
    data_dir = resolve(config["paths"]["data_dir"])
    questions = read_jsonl(data_dir / "manual" / "quyche_qa_test.jsonl")
    summary = validate_questions(questions)
    write_json(summary, resolve("results/data/quyche_qa_validation.json"))
    if args.validate_only:
        print(summary)
        return
    quyche_config: dict[str, Any] = config["data"]["quyche"]
    raw_dir = resolve(config["paths"]["data_dir"]) / "raw" / "quyche"
    files = [raw_dir / name for name in quyche_config["files"]]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu văn bản quy chế: " + ", ".join(missing))
    articles = []
    sources = []
    for path in files:
        pages = extract_text(path)
        extracted_characters = sum(len(str(page["text"]).strip()) for page in pages)
        if extracted_characters < 500:
            raise ValueError(
                f"{path.name} gần như không có lớp text; cần PDF/DOCX có thể chọn và sao chép chữ."
            )
        articles.extend(parse_structure(pages, _document_id(path.name)))
        sources.append(
            {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "pages": len(pages),
                "text_characters": extracted_characters,
            }
        )
    if not articles:
        raise ValueError("Không nhận diện được Điều nào; kiểm tra lớp text của PDF/DOCX")
    corpus = chunk_by_structure(articles, max_words=int(quyche_config["chunk"]["max_words"]))
    qrels = build_qrels(questions, corpus)
    audit_path = resolve("results/data/quyche_qa_source_audit.json")
    audit_status = {"status": "not_source_checked"}
    if audit_path.exists():
        if len(sources) != 1:
            raise ValueError("Audit hiện tại chỉ hỗ trợ một PDF nguồn")
        audit_status = audit_questions(
            questions,
            corpus,
            read_json(audit_path),
            questions_fingerprint(questions),
            sources[0]["sha256"],
        )
    processed = resolve(config["paths"]["processed_dir"])
    write_jsonl(corpus, processed / "corpus" / "quyche_corpus.jsonl")
    write_jsonl(qrels, processed / "qrels" / "quyche_test.jsonl")
    snapshot = data_dir / "manual" / "quyche_qa_smoke25_v1.jsonl"
    if snapshot.exists():
        write_jsonl(
            build_qrels(read_jsonl(snapshot), corpus),
            processed / "qrels" / "quyche_smoke25_v1.jsonl",
        )
    write_json(
        {
            "sources": sources,
            "n_articles": len(articles),
            "n_chunks": len(corpus),
            "qa": summary,
            "label_review": audit_status["status"],
            "source_audit": audit_status,
        },
        resolve("results/data/quyche_preparation.json"),
    )
    print(f"Đã ghi {len(corpus)} chunk và {len(qrels)} qrels quy chế")


if __name__ == "__main__":
    main()
