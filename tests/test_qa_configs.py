"""Kiểm tra mọi config trong configs/qa/ đọc được và nhất quán (không cần GPU hay mạng).

Lỗi config chỉ lộ ra sau vài chục phút trên Kaggle, nên bắt sớm ở đây.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import XLMRobertaConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "qa"))

from train_qa import load_config  # noqa: E402

from viqa.qa.model import SpanQAModel  # noqa: E402

CONFIGS = sorted((REPO_ROOT / "configs" / "qa").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_is_consistent(path: Path) -> None:
    cfg = load_config(path, [])
    assert cfg["exp_id"].startswith("E1.") and cfg["output_dir"] == f"outputs/qa/{cfg['exp_id']}"
    assert cfg["model"]["type"] in {"xlmr", "phobert"}
    pp, tr = cfg["preprocess"], cfg["train"]
    budget = pp["max_length"] - pp["max_question_tokens"] - 4
    assert 0 <= pp["doc_stride"] < budget
    if cfg["model"]["type"] == "phobert":
        assert pp["max_length"] <= 256 and pp["segmenter"] in {"vncorenlp", "syllable"}
    assert cfg["postprocess"]["null_threshold"] == "auto"  # τ luôn tune trên val
    assert tr["fp16"] is True  # T4 không có bf16
    assert tr["batch_size"] * tr["grad_accum"] >= 16


def test_large_configs_use_memory_savers() -> None:
    for name in ("xlmr_large.yaml", "phobert_large.yaml", "phobert_large_matched_steps.yaml"):
        tr = load_config(REPO_ROOT / "configs" / "qa" / name, [])["train"]
        assert tr["gradient_checkpointing"] and tr["batch_size"] <= 4


def test_gradient_checkpointing_trains_span_model() -> None:
    # Cùng lệnh mà train.py gọi khi gradient_checkpointing = true; loss phải backward được.
    config = XLMRobertaConfig(vocab_size=100, hidden_size=16, num_hidden_layers=2,
                              num_attention_heads=2, intermediate_size=32,
                              max_position_embeddings=64, pad_token_id=1)
    model = SpanQAModel.from_config(config)
    model.encoder.gradient_checkpointing_enable()
    model.train()
    ids = torch.randint(3, 100, (2, 16))
    out = model(ids, torch.ones_like(ids), torch.tensor([3, 0]), torch.tensor([5, 0]))
    out["loss"].backward()
    assert model.qa_head.weight.grad is not None
    assert model.encoder.embeddings.word_embeddings.weight.grad is not None
