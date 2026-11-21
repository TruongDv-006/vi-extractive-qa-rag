"""Test cho viqa.rag.reader_pipeline.ReaderPipeline (CPU, không cần index hay nhánh TV2).

Dùng retriever giả (cùng interface `search`/`batch_search` với `viqa.retrieval.base.Retriever`)
và hai loại reader: predictor giả (kiểm tra logic đóng gói chính xác) và `QAPredictor` với
encoder tí hon khởi tạo ngẫu nhiên (kiểm tra tích hợp thật với API của module QA).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from viqa.rag.reader_pipeline import ReaderPipeline

# Các trường bắt buộc của bản ghi output RAG (docs/03 §3.7).
REQUIRED_KEYS = {"qid", "question", "answer", "abstained", "cited_pids", "retrieved", "mode",
                 "retriever", "generator", "prompt_version", "top_k", "raw_output",
                 "latency_ms"}

CORPUS = [
    {"pid": "p1", "title": "Hà Nội", "text": "Hà Nội là thủ đô của Việt Nam."},
    {"pid": "p2", "title": "Huế", "text": "Huế là cố đô của Việt Nam."},
    {"pid": "p3", "title": "Sài Gòn", "text": "Thành phố Hồ Chí Minh là thành phố lớn nhất."},
    {"pid": "p4", "title": "Đà Nẵng", "text": "Đà Nẵng nằm ở miền Trung."},
]
QUESTIONS = [
    {"qid": "q1", "question": "Thủ đô của Việt Nam là gì?"},
    {"qid": "q2", "question": "Cố đô của Việt Nam là gì?"},
    {"qid": "q3", "question": "Thành phố lớn nhất là thành phố nào?"},
]


@dataclass(frozen=True)
class FakeHit:
    """Giống `viqa.retrieval.base.Hit` (không import để test không phụ thuộc nhánh TV2)."""

    pid: str
    score: float
    rank: int


class FakeRetriever:
    """Luôn trả các pid theo thứ tự cố định; đếm số câu đã truy hồi."""

    def __init__(self, pids: list[str]) -> None:
        self.pids = pids
        self.n_queries = 0

    def search(self, query: str, k: int = 10) -> list[FakeHit]:
        self.n_queries += 1
        return [FakeHit(pid, 1.0 / rank, rank) for rank, pid in enumerate(self.pids, 1)][:k]

    def batch_search(self, queries: list[str], k: int = 10) -> list[list[FakeHit]]:
        return [self.search(q, k=k) for q in queries]


class FakePredictor:
    """Trả lời bằng từ đầu tiên của đoạn có pid trong `answer_pids`; không có thì từ chối."""

    def __init__(self, answer_pids: set[str]) -> None:
        self.answer_pids = answer_pids
        self.seen: list[list[str]] = []

    def predict_over_passages(self, question: str, passages: list[dict[str, Any]]) -> dict:
        self.seen.append([p["pid"] for p in passages])
        firsts = [(p["text"].split() or [""])[0] for p in passages]
        per_passage = [{"pid": p["pid"], "text": first, "score": 1.0,
                        "is_null": p["pid"] not in self.answer_pids,
                        "candidates": [{"text": first, "score": 1.0}]}
                       for p, first in zip(passages, firsts, strict=True)]
        found = [a for a in per_passage if not a["is_null"]]
        if not found:
            return {"text": "", "score": None, "is_null": True, "pid": None,
                    "per_passage": per_passage}
        return {**found[-1], "per_passage": per_passage}


def _pipeline(predictor: Any, top_k: int = 2, pids: list[str] | None = None) -> ReaderPipeline:
    retriever = FakeRetriever(pids or ["p1", "p2", "p3", "p4"])
    return ReaderPipeline(retriever, predictor, corpus=CORPUS, top_k=top_k,
                          reader_name="E1.3", retriever_name="fake_hybrid")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ------------------------------------------------------------ predictor giả
def test_record_schema_and_citation() -> None:
    rec = _pipeline(FakePredictor({"p2"})).answer(QUESTIONS[0]["question"], qid="q1")
    assert REQUIRED_KEYS <= set(rec)
    assert rec["mode"] == "reader" and rec["generator"] == "reader:E1.3"
    assert rec["retriever"] == "fake_hybrid" and rec["prompt_version"] == "none"
    assert rec["answer"] == "Huế" and rec["raw_output"] == "Huế"
    assert rec["abstained"] is False and rec["cited_pids"] == ["p2"]
    assert rec["retrieved"] == [{"pid": "p1", "score": 1.0, "rank": 1},
                                {"pid": "p2", "score": 0.5, "rank": 2}]
    assert set(rec["latency_ms"]) == {"retrieve", "generate"}


def test_abstain_gives_empty_answer_and_no_citation() -> None:
    rec = _pipeline(FakePredictor(set())).answer("Câu không có đáp án?", qid="q0")
    assert rec["abstained"] is True and rec["answer"] == "" and rec["cited_pids"] == []
    # raw_output vẫn giữ span tốt nhất khi bỏ qua τ, để phân tích từ chối nhầm.
    assert rec["raw_output"] == "Hà"


def test_top_k_is_respected_and_text_comes_from_corpus() -> None:
    predictor = FakePredictor({"p1"})
    rec = _pipeline(predictor, top_k=3).answer("?", qid="q")
    assert predictor.seen == [["p1", "p2", "p3"]]
    assert len(rec["retrieved"]) == 3 and rec["top_k"] == 3


def test_unknown_pid_warns_and_uses_empty_text() -> None:
    pipe = _pipeline(FakePredictor(set()), top_k=1, pids=["missing"])
    with pytest.warns(UserWarning, match="missing"):
        rec = pipe.answer("?", qid="q")
    assert rec["abstained"] is True


def test_run_writes_jsonl_and_resumes(tmp_path: Path) -> None:
    out = tmp_path / "E3.8" / "test.jsonl"
    first = _pipeline(FakePredictor({"p1"}))
    first.run(QUESTIONS[:2], out, batch_size=1)
    assert [r["qid"] for r in _read_jsonl(out)] == ["q1", "q2"]

    # Giả lập phiên bị ngắt giữa lúc ghi: dòng cuối dở dang.
    with out.open("a", encoding="utf-8") as handle:
        handle.write('{"qid": "q3", "quest')
    second = _pipeline(FakePredictor({"p1"}))
    with pytest.warns(UserWarning, match="dòng hỏng"):
        results = second.run(QUESTIONS, out, batch_size=2)
    assert second.retriever.n_queries == 1  # chỉ q3 được chạy lại
    saved = _read_jsonl(out)
    assert [r["qid"] for r in saved] == ["q1", "q2", "q3"] == [r["qid"] for r in results]
    assert "Thủ" in out.read_text(encoding="utf-8")  # ensure_ascii=False

    third = _pipeline(FakePredictor({"p1"}))
    third.run(QUESTIONS, out)
    assert third.retriever.n_queries == 0 and len(_read_jsonl(out)) == 3


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        _pipeline(FakePredictor(set()), top_k=0)
    with pytest.raises(ValueError):
        _pipeline(FakePredictor(set())).run(QUESTIONS, "unused.jsonl", batch_size=0)


# ------------------------------------------------------------ QAPredictor thật (model tí hon)
@pytest.fixture(scope="module")
def tiny_xlmr(tmp_path_factory) -> Path:
    transformers = pytest.importorskip("transformers")
    from viqa.qa.model import SpanQAModel

    try:
        tok = transformers.AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
    except Exception as exc:  # noqa: BLE001 — offline
        pytest.skip(f"Không tải được tokenizer: {exc}")
    config = transformers.XLMRobertaConfig(
        vocab_size=len(tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=514, pad_token_id=tok.pad_token_id)
    ckpt = tmp_path_factory.mktemp("reader") / "checkpoint-best"
    SpanQAModel.from_config(config).save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    return ckpt


def test_with_real_qa_predictor(tiny_xlmr: Path) -> None:
    from viqa.qa.predictor import QAPredictor

    always = QAPredictor.from_pretrained(str(tiny_xlmr), null_threshold=1e6, device="cpu")
    rec = _pipeline(always, top_k=2).answer(QUESTIONS[0]["question"], qid="q1")
    assert REQUIRED_KEYS <= set(rec)
    assert not rec["abstained"] and rec["answer"]
    assert rec["cited_pids"][0] in {"p1", "p2"} and len(rec["cited_pids"]) == 1
    cited_text = next(p["text"] for p in CORPUS if p["pid"] == rec["cited_pids"][0])
    assert rec["answer"] in cited_text  # span trích từ đúng đoạn được trích dẫn

    never = QAPredictor.from_pretrained(str(tiny_xlmr), null_threshold=-1e6, device="cpu")
    rec = _pipeline(never, top_k=2).answer(QUESTIONS[0]["question"], qid="q1")
    assert rec["abstained"] and rec["answer"] == "" and rec["cited_pids"] == []
    assert rec["raw_output"]  # vẫn có span thô khi bỏ qua τ
