"""Tạo kho đoạn văn và qrels từ các split ViQuAD đã chuẩn hóa."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from viqa.common.io import read_jsonl
from viqa.text.normalize import normalize_unicode


def build_viquad_corpus(
    split_files: Iterable[str],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Gộp passage theo `pid` và tạo qrels tách theo tên split file."""
    corpus: dict[str, dict[str, Any]] = {}
    qrels_by_split: dict[str, list[dict[str, Any]]] = {}
    for filename in split_files:
        split_name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].removesuffix(".jsonl")
        qrels: list[dict[str, Any]] = []
        for record in read_jsonl(filename):
            pid = record["pid"]
            candidate = {
                "pid": pid,
                "doc_id": record["doc_id"],
                "title": normalize_unicode(record["title"]),
                "text": normalize_unicode(record["context"]),
                "source": "viquad",
                "meta": {"split_origin": record["split_origin"]},
            }
            if pid in corpus and corpus[pid]["text"] != candidate["text"]:
                raise ValueError(f"pid {pid} xuất hiện với hai đoạn văn khác nhau")
            corpus[pid] = candidate
            answers = record.get("answers", {}).get("text", [])
            qrels.append(
                {
                    "qid": record["qid"],
                    "question": normalize_unicode(record["question"]),
                    "pids": [pid],
                    "answerable": not record["is_impossible"],
                    "answers": [normalize_unicode(answer) for answer in answers],
                }
            )
        qrels_by_split[split_name] = qrels
    return [corpus[pid] for pid in sorted(corpus)], qrels_by_split
