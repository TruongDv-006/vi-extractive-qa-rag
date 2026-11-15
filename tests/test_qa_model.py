"""Test cho viqa.qa.model (span head + loss) bằng encoder XLM-R tí hon khởi tạo ngẫu nhiên.

Không tải trọng số pretrained nên chạy nhanh trên CPU.
"""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F
from transformers import XLMRobertaConfig, XLMRobertaForQuestionAnswering

from viqa.qa.model import MASK_VALUE, SpanQAModel, span_loss

VOCAB = 100


def tiny_config() -> XLMRobertaConfig:
    return XLMRobertaConfig(
        vocab_size=VOCAB, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64, pad_token_id=1,
    )


@pytest.fixture()
def model() -> SpanQAModel:
    torch.manual_seed(0)
    return SpanQAModel.from_config(tiny_config(), dropout=0.0).eval()


def make_batch(batch: int = 2, seq: int = 12, n_pad: int = 3) -> tuple[torch.Tensor, ...]:
    ids = torch.randint(5, VOCAB, (batch, seq))
    attn = torch.ones(batch, seq, dtype=torch.long)
    attn[:, seq - n_pad :] = 0
    ids[attn == 0] = 1
    return ids, attn


def test_output_shapes_and_loss(model: SpanQAModel) -> None:
    ids, attn = make_batch()
    out = model(ids, attn, torch.tensor([2, 0]), torch.tensor([4, 0]))
    assert out["start_logits"].shape == (2, 12)
    assert out["end_logits"].shape == (2, 12)
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    assert "loss" not in model(ids, attn)  # không có nhãn thì không có loss


def test_padding_is_masked(model: SpanQAModel) -> None:
    ids, attn = make_batch(n_pad=3)
    out = model(ids, attn)
    assert torch.all(out["start_logits"][:, -3:] == MASK_VALUE)
    probs = out["start_logits"].softmax(-1)
    assert torch.all(probs[:, -3:] < 1e-6)  # padding gần như không bao giờ được chọn


def test_span_loss_is_mean_of_two_cross_entropies() -> None:
    torch.manual_seed(1)
    s, e = torch.randn(3, 7), torch.randn(3, 7)
    sp, ep = torch.tensor([0, 2, 5]), torch.tensor([0, 3, 6])
    expected = (F.cross_entropy(s, sp) + F.cross_entropy(e, ep)) / 2
    assert torch.allclose(span_loss(s, e, sp, ep), expected)


def test_matches_library_qa_model_without_padding() -> None:
    """Cùng trọng số, không có padding → logits và loss trùng `XLMRobertaForQuestionAnswering`."""
    torch.manual_seed(0)
    ref = XLMRobertaForQuestionAnswering(tiny_config()).eval()
    ours = SpanQAModel.from_config(tiny_config(), dropout=0.0).eval()
    ours.encoder.load_state_dict(ref.roberta.state_dict())
    ours.qa_head.load_state_dict(ref.qa_outputs.state_dict())

    ids, attn = make_batch(n_pad=0)
    sp, ep = torch.tensor([1, 3]), torch.tensor([2, 5])
    with torch.no_grad():
        r = ref(input_ids=ids, attention_mask=attn, start_positions=sp, end_positions=ep)
        o = ours(ids, attn, sp, ep)
    assert torch.allclose(o["start_logits"], r.start_logits, atol=1e-5)
    assert torch.allclose(o["end_logits"], r.end_logits, atol=1e-5)
    assert torch.allclose(o["loss"], r.loss, atol=1e-5)


def test_loss_decreases_when_overfitting_one_batch() -> None:
    torch.manual_seed(0)
    model = SpanQAModel.from_config(tiny_config(), dropout=0.0)
    ids, attn = make_batch()
    sp, ep = torch.tensor([2, 0]), torch.tensor([4, 0])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        loss = model(ids, attn, sp, ep)["loss"]
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5


def test_save_and_load_roundtrip(model: SpanQAModel, tmp_path) -> None:
    ids, attn = make_batch()
    model.save_pretrained(tmp_path)
    loaded = SpanQAModel.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        a, b = model(ids, attn), loaded(ids, attn)
    assert torch.allclose(a["start_logits"], b["start_logits"], atol=1e-6)
    assert torch.allclose(a["end_logits"], b["end_logits"], atol=1e-6)
