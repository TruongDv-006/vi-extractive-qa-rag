"""Tạo corpus và qrels quy chế từ PDF/DOCX cùng bộ câu hỏi gán tay."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from viqa.common.config import add_common_args, load_config  # noqa: E402
from viqa.common.io import read_jsonl, write_jsonl  # noqa: E402
from viqa.common.paths import resolve  # noqa: E402
from viqa.data.chunking import chunk_by_structure  # noqa: E402
from viqa.data.quyche import extract_text, parse_structure  # noqa: E402

_ARTICLE_REF_RE = re.compile(r"Điều\s+(\d+[A-Za-z]?)(?:\s*,?\s*Khoản\s+(\d+))?", re.IGNORECASE)


def _document_id(filename: str) -> str:
    return Path(filename).stem.lower().replace("_", "-")


def build_qrels(
    questions: list[dict[str, Any]], corpus: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Ánh xạ Điều/Khoản trong nhãn tay sang PID của kho quy chế."""
    qrels: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    for question in questions:
        qid = question["qid"]
        if qid in seen_qids:
            raise ValueError(f"qid bị trùng: {qid}")
        seen_qids.add(qid)
        pids: list[str] = []
        for article_ref in question.get("article_refs", []):
            match = _ARTICLE_REF_RE.search(article_ref)
            if not match:
                raise ValueError(f"Không đọc được article_ref của {qid}: {article_ref!r}")
            article_number, clause_number = match.groups()
            matched = [
                item["pid"]
                for item in corpus
                if item["meta"]["article_number"] == article_number
                and (clause_number is None or item["meta"].get("clause_number") == clause_number)
            ]
            if not matched and clause_number is not None:
                # Điều ngắn (<= max_words) được gộp nguyên Điều nên không có clause_number
                matched = [
                    item["pid"]
                    for item in corpus
                    if item["meta"]["article_number"] == article_number
                    and item["meta"].get("clause_number") is None
                ]
            if not matched and question.get("answerable", True):
                print(f"[CẢNH BÁO] Không tìm thấy chunk cho {qid}: {article_ref}")
            pids.extend(matched)
        qrels.append(
            {
                "qid": qid,
                "question": question["question"],
                "pids": list(dict.fromkeys(pids)) if question.get("answerable", True) else [],
                "answerable": bool(question.get("answerable", True)),
                "answers": [question["answer"]] if question.get("answerable", True) else [],
                "meta": {
                    "article_refs": question.get("article_refs", []),
                    "author": question.get("author"),
                },
            }
        )
    return qrels


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    if args.dry_run:
        print(config)
        return
    quyche_config: dict[str, Any] = config["data"]["quyche"]
    raw_dir = resolve(config["paths"]["data_dir"]) / "raw" / "quyche"
    files = [raw_dir / name for name in quyche_config["files"]]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu văn bản quy chế: " + ", ".join(missing))
    articles = []
    for path in files:
        pages = extract_text(path)
        extracted_characters = sum(len(str(page["text"]).strip()) for page in pages)
        if extracted_characters < 500:
            raise ValueError(
                f"{path.name} gần như không có lớp text; cần PDF/DOCX có thể chọn và sao chép chữ."
            )
        articles.extend(parse_structure(pages, _document_id(path.name)))
    if not articles:
        raise ValueError("Không nhận diện được Điều nào; kiểm tra lớp text của PDF/DOCX")
    corpus = chunk_by_structure(articles, max_words=int(quyche_config["chunk"]["max_words"]))
    data_dir = resolve(config["paths"]["data_dir"])
    questions = read_jsonl(data_dir / "manual" / "quyche_qa_test.jsonl")
    qrels = build_qrels(questions, corpus)
    processed = resolve(config["paths"]["processed_dir"])
    write_jsonl(corpus, processed / "corpus" / "quyche_corpus.jsonl")
    write_jsonl(qrels, processed / "qrels" / "quyche_test.jsonl")
    print(f"Đã ghi {len(corpus)} chunk và {len(qrels)} qrels quy chế")


if __name__ == "__main__":
    main()
