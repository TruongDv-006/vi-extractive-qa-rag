"""Test cho viqa.lora.compare.compare_base_lora (số liệu đồ chơi, chạy CPU)."""

from __future__ import annotations

import pytest

from viqa.lora.compare import compare_base_lora


def _run(f1: float, refusal: float, n: int = 1000) -> dict:
    return {"exp_id": "x", "split": "test", "n_examples": n,
            "metrics": {"f1": f1, "false_refusal_rate": refusal}}


RUNS = {"base-hybrid": _run(30.0, 5.0), "lora-hybrid": _run(50.0, 40.0),
        "base-oracle": _run(40.0, 4.0), "lora-oracle": _run(63.6, 16.5)}


def test_delta_is_lora_minus_base_and_rows_ordered() -> None:
    out = compare_base_lora(RUNS, {"train_loss": 0.2}, metrics=("f1", "false_refusal_rate"))
    assert out["delta_lora_minus_base"]["hybrid"] == {"f1": 20.0, "false_refusal_rate": 35.0}
    assert out["delta_lora_minus_base"]["oracle"]["f1"] == 23.6
    assert [r["run"] for r in out["runs"]] == [
        "base-hybrid", "lora-hybrid", "base-oracle", "lora-oracle"]
    assert out["metrics"]["f1"] == 50.0  # dòng chính = LoRA hybrid
    assert out["train"]["train_loss"] == 0.2


def test_rejects_missing_run_and_unequal_sizes() -> None:
    with pytest.raises(ValueError, match="Thiếu"):
        compare_base_lora({k: v for k, v in RUNS.items() if k != "lora-oracle"}, {})
    with pytest.raises(ValueError, match="số câu"):
        compare_base_lora({**RUNS, "lora-oracle": _run(1.0, 1.0, n=20)}, {})
