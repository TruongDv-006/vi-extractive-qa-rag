"""Kiểm thử OOM giả lập, checkpoint và metric đọc một lượt trên CPU."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from viqa.evaluation.retrieval_metrics import evaluate
from viqa.retrieval.checkpoints import resume_count
from viqa.retrieval.dense import DenseRetriever


class Encoder:
    def __init__(self, limit=1000):
        self.limit = limit
        self.encoded = 0

    def encode(self, texts, **kwargs):
        if len(texts) > self.limit:
            raise torch.cuda.OutOfMemoryError("simulated CUDA OOM")
        self.encoded += len(texts)
        return np.array([[float(len(text)), 1.0] for text in texts], dtype=np.float32)


def test_oom_halves_batch_without_dropping_or_reordering_text():
    encoder = Encoder(limit=1)
    retriever = DenseRetriever("fake", batch_size=4, encoder=encoder)
    vectors = retriever._encode(["a", "bbb", "cc"], "query: ")
    expected = np.array([[8.0, 1.0], [10.0, 1.0], [9.0, 1.0]])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(vectors, expected, rtol=1e-6)
    assert retriever.batch_size == 1
    assert encoder.encoded == 3


def test_oom_at_batch_one_stops_instead_of_looping():
    retriever = DenseRetriever("fake", batch_size=1, encoder=Encoder(limit=0))
    with pytest.raises(torch.cuda.OutOfMemoryError, match="batch=1"):
        retriever._encode(["a"], "")


def test_loads_half_weights_on_cpu_before_moving_to_gpu(monkeypatch):
    captured = {}

    class Model:
        def __init__(self, name, **kwargs):
            captured.update(kwargs)

        def to(self, device):
            captured["moved_to"] = device

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = DenseRetriever("fake", fp16=True)._encoder()
    assert captured["device"] == "cpu"
    assert captured["model_kwargs"]["torch_dtype"] == torch.float16
    assert captured["moved_to"] == "cuda"
    assert model.max_seq_length == 512


def test_dense_resumes_and_invalidates_changed_corpus(tmp_path):
    pytest.importorskip("faiss")
    corpus = [{"pid": f"p{i}", "text": f"text {i}"} for i in range(130)]

    class Interrupted(Encoder):
        def encode(self, texts, **kwargs):
            if self.encoded >= 64:
                raise RuntimeError("interrupted")
            return super().encode(texts, **kwargs)

    first = DenseRetriever("fake", encoder=Interrupted())
    with pytest.raises(RuntimeError, match="interrupted"):
        first.build_and_save(corpus, tmp_path)
    assert (tmp_path / "partial.faiss").exists()
    second_encoder = Encoder()
    second = DenseRetriever("fake", encoder=second_encoder)
    second.build_and_save(corpus, tmp_path)
    assert second_encoder.encoded == 66
    assert second.index.ntotal == 130
    assert not (tmp_path / "partial.faiss").exists()
    third_encoder = Encoder()
    third = DenseRetriever("fake", encoder=third_encoder)
    third.build_and_save(corpus, tmp_path)
    assert third_encoder.encoded == 0
    corpus[0]["text"] = "updated text"
    third.build_and_save(corpus, tmp_path)
    assert third_encoder.encoded == 130


def test_metrics_accept_a_one_pass_iterator():
    qrels = [{"qid": "q", "pids": ["p"], "answers": []}]
    rows = [{"qid": "q", "hits": [{"pid": "p"}], "latency_ms": 2}]
    assert evaluate(iter(rows), qrels) == evaluate(rows, qrels)
    with pytest.raises(ValueError, match="trùng"):
        evaluate(iter(rows * 2), qrels)


@pytest.mark.parametrize("tail", [b'{"qi', b"\xe1\xbb"])
def test_resume_repairs_only_truncated_last_row(tmp_path, tail):
    path = tmp_path / "run.jsonl"
    valid = json.dumps({"qid": "q1"}).encode() + b"\n"
    path.write_bytes(valid + tail)
    assert resume_count(path, [{"qid": "q1"}, {"qid": "q2"}]) == 1
    assert path.read_bytes() == valid


def test_resume_does_not_hide_corruption_in_middle(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'broken\n{"qid":"q2"}\n')
    with pytest.raises(ValueError, match="giữa"):
        resume_count(path, [{"qid": "q1"}, {"qid": "q2"}])


def test_resume_adds_missing_separator(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"qid":"q1"}')
    assert resume_count(path, [{"qid": "q1"}]) == 1
    assert path.read_bytes().endswith(b"\n")


def test_eval_cli_resumes_queries_and_reuses_complete_run(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    from viqa.common.config import save_config
    from viqa.common.io import read_jsonl, write_jsonl
    from viqa.retrieval.base import Hit

    script = Path("scripts/retrieval/eval_retrieval.py")
    spec = importlib.util.spec_from_file_location("eval_retrieval_memory_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    corpus = [{"pid": "p", "text": "answer"}]
    qrels = [
        {"qid": f"q{i}", "question": f"q{i}", "pids": ["p"], "answers": [], "answerable": i != 1}
        for i in range(3)
    ]
    for i, row in enumerate(qrels):
        row["answerable"] = i != 1
    write_jsonl(corpus, tmp_path / "corpus.jsonl")
    write_jsonl(qrels, tmp_path / "qrels.jsonl")
    index = tmp_path / "index"
    index.mkdir()
    (index / "bm25.json").write_text("{}")
    config = tmp_path / "config.yaml"
    save_config(
        {
            "exp_id": "test",
            "corpus": "corpus.jsonl",
            "qrels": "qrels.jsonl",
            "index_dir": "index",
            "retriever": {"type": "bm25"},
            "eval": {"ks": [1, 10]},
        },
        config,
    )
    monkeypatch.setattr(module, "resolve", lambda path: tmp_path / path)
    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config)])
    searched = []

    class Retriever:
        fail = True

        def search(self, query, k):
            searched.append(query)
            if query == "q1" and self.fail:
                raise RuntimeError("simulated interrupt")
            return [Hit("p", 1.0, 1)]

    retriever = Retriever()
    monkeypatch.setattr(module, "build_retriever", lambda cfg: retriever)
    with pytest.raises(RuntimeError, match="interrupt"):
        module.main()
    partial = tmp_path / "outputs/retrieval/runs/test_val.partial.jsonl"
    assert [r["qid"] for r in read_jsonl(partial)] == ["q0"]
    retriever.fail = False
    searched.clear()
    module.main()
    assert "q0" not in searched
    complete = tmp_path / "outputs/retrieval/runs/test_val.jsonl"
    assert [r["qid"] for r in read_jsonl(complete)] == ["q0", "q1", "q2"]
    result_path = tmp_path / "results/retrieval/test.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["n_answerable"] == 2
    assert result["n_queries_with_gold_pids"] == 3
    # Kết quả cache từ bản cũ được sửa metadata mà không gọi encoder lại.
    result["n_answerable"] = 3
    result_path.write_text(json.dumps(result), encoding="utf-8")
    searched.clear()
    module.main()
    assert searched == []
    assert json.loads(result_path.read_text(encoding="utf-8"))["n_answerable"] == 2
