from pathlib import Path

from viqa.common.io import write_jsonl
from viqa.data.corpus import build_viquad_corpus


def test_corpus_has_unique_pid_and_matching_qrels(tmp_path: Path) -> None:
    records = [
        {
            "qid": "q1",
            "pid": "p1",
            "doc_id": "d1",
            "title": "T",
            "context": "Đoạn văn",
            "question": "Hỏi?",
            "answers": {"text": ["Đoạn"]},
            "is_impossible": False,
            "split_origin": "train",
        },
        {
            "qid": "q2",
            "pid": "p1",
            "doc_id": "d1",
            "title": "T",
            "context": "Đoạn văn",
            "question": "Không?",
            "answers": {"text": []},
            "is_impossible": True,
            "split_origin": "train",
        },
    ]
    source = tmp_path / "val.jsonl"
    write_jsonl(records, source)
    corpus, qrels = build_viquad_corpus([str(source)])
    assert len(corpus) == 1
    assert {pid for qrel in qrels["val"] for pid in qrel["pids"]} == {"p1"}
