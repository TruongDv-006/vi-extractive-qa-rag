"""Các kiểm tra bảo vệ phiên bản, nguồn số và trạng thái kết quả báo cáo."""

import csv
import json
from pathlib import Path

import pytest

from viqa.reporting.artifacts import make_figures, make_tables, scalar_metrics, tex_escape


def put(root: Path, name: str, value: dict) -> None:
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value), encoding="utf-8")


def test_versioned_regulation_and_missing_results(tmp_path):
    root = tmp_path / "results"
    for name, total, status, systems in (
        ("E6.1_quyche60_v2", 60, "complete", {"hybrid": {"metrics": {"recall@1": 94.12}}}),
        ("E6.1", 85, "partial", {"bm25": {"metrics": {"recall@1": 87.5}}}),
    ):
        put(
            root,
            f"retrieval/{name}.json",
            {
                "exp_id": "E6.1",
                "module": "retrieval",
                "split": "quyche_test",
                "n_questions_total": total,
                "status": status,
                "systems": systems,
            },
        )
    out = tmp_path / "tables"
    manifest = make_tables(root, out, tmp_path / "tex")
    with (out / "regulation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["n_total"] for r in rows} == {"60", "85"}
    assert {r["source"] for r in rows} == {"retrieval/E6.1.json", "retrieval/E6.1_quyche60_v2.json"}
    assert manifest["partial_results"] == ["retrieval/E6.1.json"]
    assert "E4.1" in manifest["missing_experiments"]
    assert len(manifest["sources_sha256"]) == 2


def test_scalar_metrics_and_tex_are_safe():
    assert scalar_metrics({"overall": {"f1": 72.07}, "complete": True}) == {"overall.f1": 72.07}
    with pytest.raises(ValueError):
        scalar_metrics({"f1": float("nan")})
    assert tex_escape("a_b%") == r"a\_b\%"


def test_hallucination_plot_only_from_merged_result(tmp_path):
    root = tmp_path / "results"
    report = make_figures(root, tmp_path / "fig", tmp_path / "shared")
    assert not report["generated"]
    assert "hallucination_distribution" in report["not_generated"]
    put(
        root,
        "hallucination/E4.1.json",
        {
            "metrics": {
                "by_condition": {"RAG": {"distribution_pct": {"dung_co_can_cu": 75, "sai_bia": 25}}}
            }
        },
    )
    report = make_figures(root, tmp_path / "fig", tmp_path / "shared")
    assert report["generated"] == ["hallucination_distribution"]
    assert not report["not_generated"]
    assert (tmp_path / "fig/hallucination_distribution.png").is_file()
