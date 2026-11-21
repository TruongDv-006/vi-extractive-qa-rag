"""Test cho viqa.qa.predictor với encoder tí hon khởi tạo ngẫu nhiên (CPU).

Chỉ kiểm tra giao diện và logic chọn câu trả lời (τ, nhiều đoạn), không kiểm tra độ chính xác.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer, RobertaConfig, XLMRobertaConfig

from viqa.qa.model import SpanQAModel
from viqa.qa.phobert_align import syllable_segmenter
from viqa.qa.predictor import QAPredictor, load_null_threshold_from_results

QUESTION = "Thủ đô của Việt Nam là gì?"
CONTEXT = "Hà Nội là thủ đô của Việt Nam. Thành phố có dân số khoảng tám triệu người."
KEYS = {"text", "score", "start_char", "end_char", "is_null", "null_score", "null_odds",
        "candidates"}


def _tokenizer(name: str):
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as exc:  # noqa: BLE001 — offline
        pytest.skip(f"Không tải được tokenizer {name}: {exc}")


def _save_tiny(tmp_path: Path, name: str, config_cls, max_pos: int, tau: float | None) -> Path:
    tok = _tokenizer(name)
    config = config_cls(vocab_size=len(tok), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32,
                        max_position_embeddings=max_pos, pad_token_id=tok.pad_token_id)
    ckpt = tmp_path / "checkpoint-best"
    SpanQAModel.from_config(config).save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    if tau is not None:
        (ckpt / "null_threshold.json").write_text(json.dumps({"null_threshold": tau}))
    return ckpt


@pytest.fixture(scope="module")
def xlmr_ckpt(tmp_path_factory) -> Path:
    return _save_tiny(tmp_path_factory.mktemp("xlmr"), "FacebookAI/xlm-roberta-base",
                      XLMRobertaConfig, 514, tau=0.5)


def test_detects_type_and_reads_threshold_file(xlmr_ckpt: Path) -> None:
    qa = QAPredictor.from_pretrained(str(xlmr_ckpt))
    assert qa.model_type == "xlmr" and qa.null_threshold == 0.5


def test_predict_returns_span_of_context_or_empty(xlmr_ckpt: Path) -> None:
    ans = QAPredictor.from_pretrained(str(xlmr_ckpt)).predict(QUESTION, CONTEXT)
    assert set(ans) == KEYS
    if ans["is_null"]:
        assert ans["text"] == "" and ans["start_char"] is None
    else:
        assert CONTEXT[ans["start_char"] : ans["end_char"]] == ans["text"]
    assert ans["is_null"] == (ans["null_odds"] > 0.5)


def test_threshold_controls_null_decision(xlmr_ckpt: Path) -> None:
    always_answer = QAPredictor.from_pretrained(str(xlmr_ckpt), null_threshold=1e6)
    never_answer = QAPredictor.from_pretrained(str(xlmr_ckpt), null_threshold=-1e6)
    assert always_answer.predict(QUESTION, CONTEXT)["text"] != ""
    assert never_answer.predict(QUESTION, CONTEXT)["is_null"]


def test_predict_batch_matches_single(xlmr_ckpt: Path) -> None:
    qa = QAPredictor.from_pretrained(str(xlmr_ckpt), null_threshold=1e6)
    pairs = [(QUESTION, CONTEXT), ("Dân số bao nhiêu?", CONTEXT)]
    batch = qa.predict_batch(pairs)
    assert len(batch) == 2
    assert batch[0]["text"] == qa.predict(*pairs[0])["text"]
    assert qa.predict_batch([]) == []


def test_predict_over_passages(xlmr_ckpt: Path) -> None:
    passages = [{"pid": "p1", "text": CONTEXT}, {"pid": "p2", "text": "Huế là cố đô."}]
    ans = QAPredictor.from_pretrained(str(xlmr_ckpt), null_threshold=1e6) \
        .predict_over_passages(QUESTION, passages)
    assert ans["pid"] in {"p1", "p2"} and ans["text"]
    assert ans["score"] == max(p["score"] for p in ans["per_passage"])
    refuse = QAPredictor.from_pretrained(str(xlmr_ckpt), null_threshold=-1e6) \
        .predict_over_passages(QUESTION, passages)
    assert refuse["is_null"] and refuse["text"] == "" and refuse["pid"] is None


def test_missing_threshold_warns(tmp_path: Path) -> None:
    ckpt = _save_tiny(tmp_path, "FacebookAI/xlm-roberta-base", XLMRobertaConfig, 514, tau=None)
    with pytest.warns(UserWarning, match="null_threshold"):
        qa = QAPredictor.from_pretrained(str(ckpt))
    assert qa.null_threshold == 0.0


def test_load_threshold_from_results(tmp_path: Path) -> None:
    path = tmp_path / "E1.1.json"
    path.write_text(json.dumps({"null_threshold": 0.265625}))
    assert load_null_threshold_from_results(path) == 0.265625


def test_phobert_predictor_without_java(tmp_path: Path) -> None:
    ckpt = _save_tiny(tmp_path, "vinai/phobert-base-v2", RobertaConfig, 258, tau=1e6)
    qa = QAPredictor.from_pretrained(str(ckpt), segment_fn=syllable_segmenter)
    assert qa.model_type == "phobert"
    ans = qa.predict(QUESTION, CONTEXT)
    assert ans["text"] and "_" not in ans["text"]
    assert CONTEXT[ans["start_char"] : ans["end_char"]] == ans["text"]
