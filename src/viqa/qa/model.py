"""Mô hình Extractive QA: encoder (thư viện) + span head và loss (nhóm tự cài).

Task: T1-TV1-07 (TV1). Đặc tả: docs/modules/03-extractive-qa.md §5.3.

Kiến trúc
---------
    input_ids ──► encoder (XLM-R/PhoBERT, `AutoModel`) ──► H ∈ R^{B×T×d}
              ──► dropout ──► Linear(d, 2) ──► logits ∈ R^{B×T×2}
              ──► tách thành start_logits, end_logits ∈ R^{B×T}

Loss = (CE(start_logits, start) + CE(end_logits, end)) / 2, softmax lấy trên trục token.
Token padding bị gán logit âm rất lớn trước softmax để xác suất của chúng ≈ 0.
Câu không có đáp án có nhãn (0, 0), tức token CLS, nên mô hình học được "null score".
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

HEAD_FILE = "span_head.pt"
HEAD_CONFIG_FILE = "span_head_config.json"
# Giá trị âm đủ lớn để softmax ≈ 0 nhưng vẫn nằm trong phạm vi fp16 (min ≈ -65504).
MASK_VALUE = -1e4


class SpanQAModel(nn.Module):
    """Encoder + span head dự đoán vị trí bắt đầu/kết thúc của đáp án trên từng token."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)
        hidden = encoder.config.hidden_size
        self.qa_head = nn.Linear(hidden, 2)
        # Khởi tạo giống head của BERT: trọng số N(0, 0.02), bias 0.
        nn.init.normal_(self.qa_head.weight, std=0.02)
        nn.init.zeros_(self.qa_head.bias)

    @classmethod
    def from_encoder_name(cls, name: str, dropout: float = 0.1) -> SpanQAModel:
        """Nạp encoder pretrained từ HF Hub (vd. `FacebookAI/xlm-roberta-base`), head mới."""
        # add_pooling_layer=False: QA không dùng pooler, bỏ đi cho nhẹ và tránh cảnh báo.
        encoder = AutoModel.from_pretrained(name, add_pooling_layer=False)
        return cls(encoder, dropout=dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        start_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Trả `start_logits`, `end_logits` (B×T) và `loss` nếu có nhãn."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
        logits = self.qa_head(self.dropout(hidden))  # B×T×2
        start_logits, end_logits = logits.unbind(dim=-1)  # mỗi cái B×T

        # Mask padding (attention_mask = 0) để không bao giờ được chọn làm đáp án.
        pad = attention_mask == 0
        start_logits = start_logits.masked_fill(pad, MASK_VALUE)
        end_logits = end_logits.masked_fill(pad, MASK_VALUE)

        out = {"start_logits": start_logits, "end_logits": end_logits}
        if start_positions is not None and end_positions is not None:
            out["loss"] = span_loss(start_logits, end_logits, start_positions, end_positions)
        return out

    def save_pretrained(self, path: str | Path) -> None:
        """Lưu encoder (định dạng HF) + trọng số và config của span head."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path)
        torch.save(self.qa_head.state_dict(), path / HEAD_FILE)
        (path / HEAD_CONFIG_FILE).write_text(
            json.dumps({"dropout": self.dropout_p}, indent=2), encoding="utf-8"
        )

    @classmethod
    def from_pretrained(cls, path: str | Path) -> SpanQAModel:
        """Nạp lại model đã lưu bằng `save_pretrained`."""
        path = Path(path)
        head_cfg = json.loads((path / HEAD_CONFIG_FILE).read_text(encoding="utf-8"))
        encoder = AutoModel.from_pretrained(path, add_pooling_layer=False)
        model = cls(encoder, dropout=head_cfg["dropout"])
        model.qa_head.load_state_dict(torch.load(path / HEAD_FILE, map_location="cpu"))
        return model

    @classmethod
    def from_config(cls, config: AutoConfig, dropout: float = 0.1) -> SpanQAModel:
        """Tạo model khởi tạo ngẫu nhiên từ config (dùng trong test với encoder tí hon)."""
        return cls(AutoModel.from_config(config, add_pooling_layer=False), dropout=dropout)


def span_loss(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    start_positions: torch.Tensor,
    end_positions: torch.Tensor,
) -> torch.Tensor:
    """Loss = trung bình cross-entropy của vị trí bắt đầu và vị trí kết thúc.

    Tính bằng float32 để ổn định khi huấn luyện fp16. Nhãn nằm ngoài [0, T) (không xảy ra
    với preprocess của nhóm) được kẹp về CLS cho an toàn.
    """
    seq_len = start_logits.size(1)
    start_positions = start_positions.clamp(0, seq_len - 1)
    end_positions = end_positions.clamp(0, seq_len - 1)
    loss_start = F.cross_entropy(start_logits.float(), start_positions)
    loss_end = F.cross_entropy(end_logits.float(), end_positions)
    return (loss_start + loss_end) / 2
