import numpy as np
import pytest

from viqa.evaluation.retrieval_analysis import (
    RankingStats,
    assert_disjoint_queries,
    best_trial,
    evaluate_articles,
)
from viqa.retrieval.ablation import BM25Grid, fusion_sweep
from viqa.retrieval.bm25 import BM25Retriever
from viqa.text.tokenize import tokenize_for_bm25


@pytest.mark.parametrize("stopwords", [False, True])
def test_numpy_grid_matches_reference_bm25_scores_and_ranks(stopwords):
    corpus = [
        {"pid": "p1", "text": "hà nội là thủ đô của việt nam"},
        {"pid": "p2", "text": "đà nẵng là thành phố biển"},
        {"pid": "p3", "text": "hà nội và thành phố hồ chí minh"},
        {"pid": "p4", "text": "hà nội và thành phố hồ chí minh"},
    ]
    parameters = [(0.9, 0.5), (1.5, 0.75), (2.0, 0.9)]
    tokens = [tokenize_for_bm25(p["text"]) for p in corpus]
    grid = BM25Grid([p["pid"] for p in corpus], tokens, parameters, stopwords)
    for query in ["hà nội", "và là", "biển biển thành phố", "từkhôngtồntại"]:
        actual = grid.search(tokenize_for_bm25(query), 2)
        for (k1, b), hits in zip(parameters, actual, strict=True):
            reference = BM25Retriever(k1=k1, b=b, stopwords=stopwords)
            reference.build(corpus)
            expected = reference.search(query, 2)
            assert [h.pid for h in hits] == [h.pid for h in expected]
            np.testing.assert_allclose(
                [h.score for h in hits], [h.score for h in expected], rtol=1e-12, atol=1e-12
            )


def test_stopwords_true_filters_function_words_but_keeps_negation():
    assert tokenize_for_bm25("là và của không chưa gì", stopwords=True) == ["không", "chưa", "gì"]
    assert tokenize_for_bm25("là và của", stopwords=False) == ["là", "và", "của"]


def test_ranking_stats_matches_expected_and_blocks_test_selection():
    stats = RankingStats()
    stats.add(["p0", "p1"], {"p1"})
    stats.add(["p2"], {"p2"})
    assert stats.metrics()["recall@1"] == 50
    assert stats.metrics()["mrr@10"] == 75
    with pytest.raises(ValueError, match="val"):
        best_trial([{"split": "test", "metrics": stats.metrics()}])


def test_cached_fusion_uses_real_production_formula_and_checks_qids():
    qrels = [{"qid": "q1", "question": "q", "pids": ["a"]}]
    sparse = [
        {
            "qid": "q1",
            "hits": [{"pid": "a", "score": 4.0, "rank": 1}, {"pid": "b", "score": 2.0, "rank": 2}],
        }
    ]
    dense = [
        {
            "qid": "q1",
            "hits": [{"pid": "c", "score": 1.0, "rank": 1}, {"pid": "a", "score": 0.9, "rank": 2}],
        }
    ]
    trials = fusion_sweep(qrels, iter(sparse), iter(dense), [60], [0.5], [2])
    assert trials[0]["metrics"]["recall@1"] == 100
    with pytest.raises(ValueError, match="thứ tự"):
        fusion_sweep(qrels, iter(sparse), iter([{**dense[0], "qid": "other"}]), [60], [0.5], [2])
    with pytest.raises(ValueError, match="ứng viên"):
        fusion_sweep(qrels, iter(sparse), iter(dense), [60], [0.5], [101])


def test_article_metrics_deduplicate_and_exclude_noans_from_denominator():
    corpus = [
        {"pid": p, "doc_id": "d", "meta": {"article_number": a}}
        for p, a in [("a1", "1"), ("a2", "1"), ("b", "2")]
    ]
    qrels = [
        {"qid": "q1", "pids": ["b"], "answerable": True},
        {"qid": "q2", "pids": [], "answerable": False},
    ]
    run = [
        {"qid": "q1", "hits": [{"pid": p} for p in ["a1", "a2", "b"]]},
        {"qid": "q2", "hits": [{"pid": "a1"}]},
    ]
    result = evaluate_articles(iter(run), qrels, corpus)
    assert result["n_unanswerable_excluded"] == 1
    assert result["metrics"]["n_examples"] == 1
    assert result["metrics"]["recall@1"] == 0
    assert result["metrics"]["mrr@10"] == 50


def test_window_chunking_is_bounded_and_keeps_all_words():
    from viqa.retrieval.quyche_experiments import chunk_variants

    words = [f"word{i}" for i in range(500)]
    articles = [
        {
            "document_id": "d",
            "number": "1",
            "title": "Phạm vi",
            "preamble": [" ".join(words)],
            "clauses": [],
            "page_start": 1,
        }
    ]
    variants = chunk_variants(articles)
    windows = variants["window200"]
    assert len({p["pid"] for p in windows}) == len(windows)
    assert max(len(p["text"].split()) for p in windows) <= 200
    observed = {word for p in windows for word in p["text"].split()}
    assert set(words) <= observed
    with pytest.raises(ValueError, match="Window"):
        chunk_variants(articles, window_words=200, stride=201)


def test_error_sampling_is_reproducible_and_only_contains_misses():
    from viqa.retrieval.week3 import sample_errors

    corpus = [
        {"pid": "gold", "title": "A", "text": "gold answer"},
        {"pid": "wrong", "title": "B", "text": "irrelevant"},
    ]
    qrels = [
        {
            "qid": f"q{i}",
            "question": f"question {i}",
            "answers": ["answer"],
            "answerable": True,
            "pids": ["gold"],
        }
        for i in range(70)
    ]
    run = [{"qid": q["qid"], "hits": [{"pid": "wrong", "rank": 1, "score": 1.0}]} for q in qrels]
    first, total = sample_errors(iter(run), qrels, corpus, count=50, seed=42)
    second, _ = sample_errors(iter(run), qrels, corpus, count=50, seed=42)
    assert total == 70 and len(first) == 50
    assert [r["qid"] for r in first] == [r["qid"] for r in second]
    assert all(r["top1_pid"] not in {"gold"} for r in first)


def test_public_error_csv_does_not_redistribute_viquad_text(tmp_path, monkeypatch):
    import csv

    from viqa.common.io import write_jsonl
    from viqa.retrieval import week3

    corpus = [
        {"pid": "gold", "title": "A", "text": "private gold text"},
        {"pid": "wrong", "title": "B", "text": "private retrieved text"},
    ]
    questions = [
        {
            "qid": f"q{i}",
            "question": f"private question {i}",
            "answers": [],
            "answerable": False,
            "pids": ["gold"],
        }
        for i in range(50)
    ]
    run = [
        {"qid": q["qid"], "hits": [{"pid": "wrong", "score": 1.0, "rank": 1}]} for q in questions
    ]
    write_jsonl(corpus, tmp_path / "corpus.jsonl")
    write_jsonl(questions, tmp_path / "qrels.jsonl")
    write_jsonl(run, tmp_path / "run.jsonl")
    monkeypatch.setattr(week3, "resolve", lambda path: tmp_path / path)
    cfg = {
        "seed": 42,
        "corpus": "corpus.jsonl",
        "errors": {
            "split": "test",
            "run": "run.jsonl",
            "qrels": "qrels.jsonl",
            "labels": "none.json",
        },
    }
    summary = week3.error_analysis(cfg)
    public = tmp_path / summary["csv"]
    with public.open(encoding="utf-8-sig") as handle:
        fields = csv.DictReader(handle).fieldnames
    assert not {"question", "answers", "gold_text", "top1_text"} & set(fields)
    assert "private gold text" not in public.read_text(encoding="utf-8-sig")
    assert (tmp_path / summary["private_context_csv"]).exists()


def test_sweep_rejects_hidden_test_qids_and_duplicate_validation_queries():
    assert_disjoint_queries([{"qid": "val1"}], [{"qid": "test1"}])
    with pytest.raises(ValueError, match="test qid"):
        assert_disjoint_queries([{"qid": "test1"}], [{"qid": "test1"}])
    with pytest.raises(ValueError, match="trùng"):
        assert_disjoint_queries([{"qid": "val1"}, {"qid": "val1"}], [])
