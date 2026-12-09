"""Test end-to-end thu nhỏ cho viqa.qa.train.run trên data/samples (CPU).

Dùng tokenizer XLM-R thật (tải từ HF Hub, chỉ tokenizer) và encoder tí hon khởi tạo ngẫu nhiên,
nên chỉ kiểm tra pipeline chạy thông và ghi đúng file, không kiểm tra điểm số.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer, RobertaConfig, XLMRobertaConfig

from viqa.qa.model import SpanQAModel
from viqa.qa.train import bootstrap_ci95, run, run_eval, subsample

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples" / "viquad_sample.jsonl"
TOKENIZER = "FacebookAI/xlm-roberta-base"


def test_subsample_is_deterministic() -> None:
    recs = [{"qid": str(i)} for i in range(100)]
    a, b = subsample(recs, 0.2, 42), subsample(recs, 0.2, 42)
    assert a == b and len(a) == 20
    assert subsample(recs, 1.0, 42) is recs


def test_bootstrap_ci95_brackets_point_estimate() -> None:
    # 4 câu: 2 đúng hẳn, 1 sai hẳn, 1 NoAns trả rỗng (đúng) → EM = 75, F1 = 75.
    recs = [
        {"qid": "a", "answers": {"text": ["Hà Nội"]}},
        {"qid": "b", "answers": {"text": ["1945"]}},
        {"qid": "c", "answers": {"text": ["sông Hồng"]}},
        {"qid": "d", "answers": {"text": []}, "is_impossible": True},
    ]
    preds = {"a": "Hà Nội", "b": "1945", "c": "Huế", "d": ""}
    ci = bootstrap_ci95(preds, recs, n=200, seed=42)
    assert set(ci) == {"exact", "f1"}
    for low, high in ci.values():
        assert 0.0 <= low <= 75.0 <= high <= 100.0  # thang 0–100, bao điểm ước lượng
    assert ci == bootstrap_ci95(preds, recs, n=200, seed=42)  # cùng seed → cùng kết quả
    perfect = bootstrap_ci95({"a": "Hà Nội"}, recs[:1], n=50)
    assert perfect == {"exact": [100.0, 100.0], "f1": [100.0, 100.0]}


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as exc:  # offline
        pytest.skip(f"Không tải được tokenizer: {exc}")


def _tiny_cfg(tokenizer, tmp_path: Path) -> dict:
    """Config huấn luyện thu nhỏ trên data/samples với encoder 1 lớp khởi tạo ngẫu nhiên."""
    config = XLMRobertaConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=514, pad_token_id=tokenizer.pad_token_id,
    )
    return {
        "exp_id": "E_test",
        "seed": 42,
        "output_dir": str(tmp_path / "out"),
        "results_dir": str(tmp_path / "results"),
        "save_checkpoint": True,
        "model": {"name": TOKENIZER},
        "data": {"train": str(SAMPLES), "val": str(SAMPLES), "train_fraction": 0.5},
        "preprocess": {"max_length": 128, "doc_stride": 32, "max_question_tokens": 32},
        "train": {"learning_rate": 1e-3, "num_epochs": 1, "batch_size": 8, "fp16": True,
                  "eval_batch_size": 16, "log_every": 1000},
        "postprocess": {"null_threshold": 0.0},
        "wandb": {"enabled": False},
        "_model": SpanQAModel.from_config(config),
    }


def test_run_end_to_end_on_samples(tokenizer, tmp_path: Path) -> None:
    result = run(_tiny_cfg(tokenizer, tmp_path))

    assert result["n_examples"] == 50 and result["n_train_examples"] == 25
    assert result["hardware"] in ("CPU",) or "x" in result["hardware"]
    for key in ("exact", "f1", "HasAns_f1", "NoAns_exact", "best_f1", "best_f1_thresh"):
        assert key in result["metrics"]
    saved = json.loads((tmp_path / "results" / "E_test.json").read_text(encoding="utf-8"))
    assert saved["exp_id"] == "E_test" and "_model" not in saved["config"]
    preds = json.loads((tmp_path / "out" / "predictions_val.json").read_text(encoding="utf-8"))
    assert len(preds) == 50
    assert (tmp_path / "out" / "checkpoint-best" / "span_head.pt").exists()
    assert (tmp_path / "out" / "nbest_val.jsonl").exists()


def test_run_eval_uses_val_threshold_on_test(tokenizer, tmp_path: Path) -> None:
    # Huấn luyện tí hon với τ = auto, sau đó run_eval đánh giá "test" (dùng lại data/samples).
    cfg = _tiny_cfg(tokenizer, tmp_path)
    cfg["postprocess"] = {"null_threshold": "auto"}
    cfg["data"]["test"] = str(SAMPLES)
    run(cfg)
    ckpt = tmp_path / "out" / "checkpoint-best"
    saved_tau = json.loads((ckpt / "null_threshold.json").read_text(encoding="utf-8"))
    assert saved_tau["tuned_on"] == "val"

    del cfg["_model"]  # run_eval phải nạp lại model từ checkpoint
    result = run_eval(cfg, split="test")
    assert result["split"] == "test" and result["n_examples"] == 50
    assert result["null_threshold"] == result["val_metrics"]["best_f1_thresh"]
    assert result["val_metrics"]["f1"] == result["val_metrics"]["best_f1"]  # τ tối ưu trên val
    assert "best_f1" not in result["metrics"]  # không có "τ tốt nhất trên test"
    assert "train_val_metrics" in result and "history" in result  # giữ thông tin huấn luyện
    assert "null_threshold_used" not in result and "train_null_threshold" in result
    assert result["eval_config"]["postprocess"]["null_threshold"] == "auto"
    low, high = result["ci95"]["f1"]
    assert low <= result["metrics"]["f1"] <= high  # CI bootstrap bao F1 test
    for name in ("predictions_test.json", "null_odds_test.json", "nbest_test.jsonl"):
        assert (tmp_path / "out" / name).exists()


def test_run_and_eval_phobert_without_java(tmp_path: Path) -> None:
    # PhoBERT: tokenizer thật (chậm, không offset) + bộ tách âm tiết (không cần Java/VnCoreNLP).
    try:
        pho_tok = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
    except Exception as exc:  # noqa: BLE001 — offline
        pytest.skip(f"Không tải được tokenizer PhoBERT: {exc}")
    config = RobertaConfig(
        vocab_size=len(pho_tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=258, pad_token_id=pho_tok.pad_token_id,
    )
    cfg = {
        "exp_id": "E_pho", "seed": 42,
        "output_dir": str(tmp_path / "out"), "results_dir": str(tmp_path / "results"),
        "model": {"name": "vinai/phobert-base-v2", "type": "phobert"},
        "data": {"train": str(SAMPLES), "val": str(SAMPLES), "test": str(SAMPLES),
                 "train_fraction": 0.5},
        "preprocess": {"max_length": 128, "doc_stride": 32, "max_question_tokens": 32,
                       "segmenter": "syllable"},
        "train": {"learning_rate": 1e-3, "num_epochs": 1, "batch_size": 8,
                  "eval_batch_size": 16, "log_every": 1000},
        "postprocess": {"null_threshold": "auto"},
        "wandb": {"enabled": False},
        "_model": SpanQAModel.from_config(config),
    }
    result = run(cfg)
    assert result["n_examples"] == 50
    preds = json.loads((tmp_path / "out" / "predictions_val.json").read_text(encoding="utf-8"))
    assert not any("_" in text for text in preds.values())  # đáp án cắt từ văn bản gốc
    del cfg["_model"]
    assert run_eval(cfg, split="test")["split"] == "test"
