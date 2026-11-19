from viqa.evaluation.retrieval_metrics import evaluate


def test_retrieval_metrics_on_toy_run() -> None:
    qrels = [
        {
            "qid": "q1",
            "question": "a",
            "pids": ["p1"],
            "answerable": True,
            "answers": ["alpha"],
        },
        {
            "qid": "q2",
            "question": "b",
            "pids": ["p2"],
            "answerable": True,
            "answers": ["beta"],
        },
    ]
    run = [
        {"qid": "q1", "hits": [{"pid": "p1"}], "retriever": "toy", "latency_ms": 2},
        {
            "qid": "q2",
            "hits": [{"pid": "p3"}, {"pid": "p2"}],
            "retriever": "toy",
            "latency_ms": 4,
        },
    ]
    corpus = [
        {"pid": "p1", "text": "Đáp án alpha"},
        {"pid": "p2", "text": "Đáp án beta"},
        {"pid": "p3", "text": "Nhiễu"},
    ]
    metrics = evaluate(run, qrels, [1, 5], corpus=corpus)
    assert metrics["recall@1"] == 50.0
    assert metrics["recall@5"] == 100.0
    assert metrics["mrr@10"] == 75.0
    assert metrics["ndcg@10"] == 81.55
    assert metrics["answer_recall@1"] == 50.0
    assert metrics["answer_recall@5"] == 100.0
