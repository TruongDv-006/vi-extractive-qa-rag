"""Test cho viqa.qa.sweep.merge_sweep (gộp kết quả sweep learning rate E1.7)."""

from __future__ import annotations

import pytest

from viqa.qa.sweep import get_dotted, merge_sweep


def _result(exp_id: str, lr: float, f1: float, split: str = "val") -> dict:
    return {
        "exp_id": exp_id, "split": split, "config_path": "configs/qa/xlmr_base.yaml",
        "config": {"train": {"learning_rate": lr}}, "null_threshold_used": 0.1,
        "metrics": {"exact": f1 - 10, "f1": f1, "HasAns_f1": f1 + 1, "NoAns_exact": f1 - 5},
        "best_epoch": 1, "runtime_minutes": 11.0, "wandb_url": "",
    }


def test_get_dotted() -> None:
    assert get_dotted({"a": {"b": {"c": 3}}}, "a.b.c") == 3


def test_merge_sorts_by_param_and_picks_best_by_val_f1() -> None:
    results = [_result("E1.7-lr5e-5", 5e-5, 50.0), _result("E1.7-lr2e-5", 2e-5, 55.0),
               _result("E1.7-lr3e-5", 3e-5, 52.0)]
    merged = merge_sweep(results, "E1.7", "train.learning_rate")
    assert [r["train.learning_rate"] for r in merged["runs"]] == [2e-5, 3e-5, 5e-5]
    assert merged["best"]["exp_id"] == "E1.7-lr2e-5"
    assert merged["metrics"]["f1"] == 55.0 and merged["split"] == "val"
    assert merged["exp_id"] == "E1.7"


def test_string_lr_from_yaml_is_converted() -> None:
    # PyYAML đọc "2e-5" (không có dấu chấm) thành chuỗi; merge vẫn phải sắp xếp đúng theo số.
    results = [_result("a", "5e-5", 50.0), _result("b", "2e-5", 51.0)]
    merged = merge_sweep(results, "E1.7", "train.learning_rate")
    assert [r["exp_id"] for r in merged["runs"]] == ["b", "a"]


def test_rejects_test_split_and_empty() -> None:
    with pytest.raises(ValueError, match="val"):
        merge_sweep([_result("a", 2e-5, 50.0, split="test")], "E1.7", "train.learning_rate")
    with pytest.raises(ValueError, match="rỗng"):
        merge_sweep([], "E1.7", "train.learning_rate")


def test_rejects_duplicate_param_values() -> None:
    with pytest.raises(ValueError, match="cùng giá trị"):
        merge_sweep([_result("a", 2e-5, 50.0), _result("b", 2e-5, 51.0)], "E1.7",
                    "train.learning_rate")
