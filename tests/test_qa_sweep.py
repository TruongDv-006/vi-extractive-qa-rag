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


def _grid_result(exp_id: str, max_length: int, stride: int, f1: float) -> dict:
    r = _result(exp_id, 3e-5, f1)
    r["config"]["preprocess"] = {"max_length": max_length, "doc_stride": stride}
    return r


def test_grid_sweep_over_two_params() -> None:
    # E1.5: lưới max_length × doc_stride; sắp theo bộ (max_length, doc_stride), giữ kiểu int.
    results = [_grid_result("E1.5-L512-S64", 512, 64, 54.0),
               _grid_result("E1.5-L256-S128", 256, 128, 50.0),
               _grid_result("E1.5-L256-S64", 256, 64, 51.0),
               _grid_result("E1.5-L384-S128", 384, 128, 55.0)]
    params = ["preprocess.max_length", "preprocess.doc_stride"]
    merged = merge_sweep(results, "E1.5", params)
    assert [r["exp_id"] for r in merged["runs"]] == [
        "E1.5-L256-S64", "E1.5-L256-S128", "E1.5-L384-S128", "E1.5-L512-S64"]
    assert merged["runs"][0]["preprocess.max_length"] == 256
    assert isinstance(merged["runs"][0]["preprocess.max_length"], int)
    assert merged["best"]["exp_id"] == "E1.5-L384-S128"
    assert merged["param"] == params


def test_grid_rejects_duplicate_combination_only() -> None:
    # Trùng một khóa là bình thường trong lưới; chỉ trùng cả bộ giá trị mới là lỗi.
    params = ["preprocess.max_length", "preprocess.doc_stride"]
    ok = [_grid_result("a", 256, 64, 50.0), _grid_result("b", 256, 128, 51.0)]
    assert len(merge_sweep(ok, "E1.5", params)["runs"]) == 2
    with pytest.raises(ValueError, match="cùng giá trị"):
        merge_sweep([_grid_result("a", 256, 64, 50.0), _grid_result("b", 256, 64, 51.0)],
                    "E1.5", params)


def test_string_param_values() -> None:
    # E1.6: segmenter là chuỗi, không phải số.
    results = []
    for exp_id, seg, f1 in (("E1.6-vncorenlp", "vncorenlp", 60.0), ("E1.6-syllable", "syllable",
                                                                    55.0)):
        r = _result(exp_id, 3e-5, f1)
        r["config"]["preprocess"] = {"segmenter": seg}
        results.append(r)
    merged = merge_sweep(results, "E1.6", "preprocess.segmenter")
    assert [r["preprocess.segmenter"] for r in merged["runs"]] == ["syllable", "vncorenlp"]
    assert merged["best"]["exp_id"] == "E1.6-vncorenlp"
    assert merged["param"] == "preprocess.segmenter"


def test_rejects_duplicate_param_values() -> None:
    with pytest.raises(ValueError, match="cùng giá trị"):
        merge_sweep([_result("a", 2e-5, 50.0), _result("b", 2e-5, 51.0)], "E1.7",
                    "train.learning_rate")


def test_cli_grid_sweep_with_repeated_param(tmp_path) -> None:
    # Gọi đúng dòng lệnh như notebook run_qa: --param lặp lại rồi mới đến các file. Bản cũ dùng
    # nargs="+" làm argparse nuốt luôn các file vào --param (lỗi trên Kaggle ngày 01/12/2026).
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    files = []
    for exp, length, f1 in (("E1.5-L256-S64", 256, 50.0), ("E1.5-L384-S64", 384, 55.0)):
        path = tmp_path / f"{exp}.json"
        path.write_text(json.dumps(_grid_result(exp, length, 64, f1)), encoding="utf-8")
        files.append(str(path))
    out = tmp_path / "E1.5.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "qa" / "merge_sweep.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--sweep-id", "E1.5", "--param", "preprocess.max_length",
         "--param", "preprocess.doc_stride", *files, "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.returncode == 0, proc.stderr
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged["param"] == ["preprocess.max_length", "preprocess.doc_stride"]
    assert merged["best"]["exp_id"] == "E1.5-L384-S64"
