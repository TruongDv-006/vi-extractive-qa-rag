"""API suy luận Extractive QA cho reader pipeline (E3.8) và demo.

Task: T2-TV1-04 (TV1). Đặc tả: docs/modules/03-extractive-qa.md §5.6, giao diện docs/03 §5.

Dùng:
    qa = QAPredictor.from_pretrained("truongdinh/viqa-xlmr-base-E1.1")   # hoặc thư mục local
    qa.predict("Thủ đô của Việt Nam là gì?", "Hà Nội là thủ đô của Việt Nam.")
    qa.predict_over_passages(question, [{"pid": "vq_0001_000", "text": "..."}, ...])

Mọi bước dùng lại đúng code lúc huấn luyện/đánh giá (tiền xử lý theo loại model, cửa sổ trượt,
n-best, ngưỡng null τ), nên câu trả lời ở demo khớp với số đo trong báo cáo.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from viqa.qa.model import SpanQAModel
from viqa.qa.phobert_align import SegmentFn
from viqa.qa.postprocess import collect_nbest
from viqa.qa.train import (
    THRESHOLD_FILE,
    _resolve_checkpoint,
    make_featurizers,
    predict_logits,
)

# Tham số tiền xử lý mặc định theo loại model (docs/modules/03 §6).
DEFAULT_PREPROCESS = {
    "xlmr": {"max_length": 384, "doc_stride": 128, "max_question_tokens": 64},
    "phobert": {"max_length": 256, "doc_stride": 128, "max_question_tokens": 64,
                "segmenter": "vncorenlp", "vncorenlp_dir": "outputs/cache/vncorenlp"},
}


class QAPredictor:
    """Bọc model + tokenizer + τ; trả câu trả lời dạng dict cho từng cặp (câu hỏi, đoạn văn)."""

    def __init__(
        self,
        model: SpanQAModel,
        tokenizer: Any,
        model_type: str,
        null_threshold: float,
        preprocess: dict[str, Any] | None = None,
        n_best: int = 20,
        max_answer_tokens: int = 30,
        batch_size: int = 32,
        segment_fn: SegmentFn | None = None,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.null_threshold = float(null_threshold)
        self.n_best, self.max_answer_tokens, self.batch_size = n_best, max_answer_tokens, batch_size
        pp = {**DEFAULT_PREPROCESS[model_type], **(preprocess or {})}
        cfg = {"model": {"type": model_type}, "preprocess": pp, "_segment_fn": segment_fn}
        # Chỉ cần hàm tiền xử lý cho suy luận (feature có offset_mapping, không có nhãn).
        _, self._prep_eval = make_featurizers(cfg, tokenizer)

    @classmethod
    def from_pretrained(
        cls,
        path_or_hub_id: str,
        cfg: dict[str, Any] | None = None,
        null_threshold: float | None = None,
        model_type: str | None = None,
        segment_fn: SegmentFn | None = None,
        device: str | None = None,
    ) -> QAPredictor:
        """Nạp checkpoint (thư mục `checkpoint-best` hoặc HF Hub id, cần HF_TOKEN nếu private).

        - Loại model tự nhận biết: tokenizer nhanh (có offset) là XLM-R, ngược lại là PhoBERT.
          Truyền `model_type` để chỉ định rõ.
        - τ lấy theo thứ tự: tham số `null_threshold` → file `null_threshold.json` cạnh
          checkpoint (do train.py ghi) → 0.0 kèm cảnh báo.
        - `cfg` (tùy chọn) là config thí nghiệm: lấy `preprocess` và `postprocess` từ đó để suy
          luận giống hệt lúc đánh giá.
        """
        ckpt = _resolve_checkpoint(path_or_hub_id)
        tokenizer = AutoTokenizer.from_pretrained(ckpt)
        model = SpanQAModel.from_pretrained(ckpt)
        model_type = model_type or ("xlmr" if getattr(tokenizer, "is_fast", False) else "phobert")
        if null_threshold is None:
            tau_file = ckpt / THRESHOLD_FILE
            if tau_file.exists():
                null_threshold = json.loads(tau_file.read_text(encoding="utf-8"))["null_threshold"]
            else:
                warnings.warn(f"Không có {THRESHOLD_FILE} trong {path_or_hub_id}; dùng τ = 0. "
                              "Truyền null_threshold (τ đã tune trên val) để đúng như báo cáo.",
                              stacklevel=2)
                null_threshold = 0.0
        post = (cfg or {}).get("postprocess", {})
        return cls(model, tokenizer, model_type, null_threshold,
                   preprocess=(cfg or {}).get("preprocess"),
                   n_best=int(post.get("n_best", 20)),
                   max_answer_tokens=int(post.get("max_answer_tokens", 30)),
                   segment_fn=segment_fn, device=device)

    # ------------------------------------------------------------ suy luận
    def predict(self, question: str, context: str) -> dict[str, Any]:
        """Trả `{text, score, start_char, end_char, is_null, null_score, null_odds, candidates}`.

        `text = ""` và `is_null = True` khi `null_odds > τ` (đoạn văn không chứa đáp án).
        `score` là điểm span tốt nhất (start_logit + end_logit), dùng để so giữa các đoạn.
        """
        return self.predict_batch([(question, context)])[0]

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        """Như `predict` cho nhiều cặp (chạy model theo lô)."""
        if not pairs:
            return []
        records = [{"qid": str(i), "question": q, "context": c}
                   for i, (q, c) in enumerate(pairs)]
        feats = self._prep_eval(records)
        use_fp16 = self.device.type == "cuda"
        s_log, e_log = predict_logits(self.model, feats, self.batch_size, self.device, use_fp16)
        nbest = collect_nbest(records, feats, s_log, e_log, n_best=self.n_best,
                              max_answer_tokens=self.max_answer_tokens)
        return [self._answer(nbest[r["qid"]]) for r in records]

    def predict_over_passages(
        self, question: str, passages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Đọc từng đoạn (`{"pid", "text"}`, schema docs/03 §3.2) và chọn câu trả lời chung.

        Trong các đoạn KHÔNG bị coi là null (null_odds ≤ τ), lấy span có `score` cao nhất và
        trả kèm `pid`. Nếu mọi đoạn đều null thì từ chối: `text = ""`, `is_null = True`,
        `pid = None`. `per_passage` giữ kết quả từng đoạn để phân tích lỗi.
        Lưu ý: `score` là logit thô nên so giữa các đoạn chỉ mang tính xấp xỉ (cách làm phổ biến
        của reader trong open-domain QA, vd. DrQA); nhóm không chuẩn hóa thêm.
        """
        answers = self.predict_batch([(question, p["text"]) for p in passages])
        per_passage = [{**ans, "pid": p["pid"]} for p, ans in zip(passages, answers, strict=True)]
        found = [a for a in per_passage if not a["is_null"]]
        if not found:
            return {"text": "", "score": None, "start_char": None, "end_char": None,
                    "is_null": True, "pid": None, "per_passage": per_passage}
        best = max(found, key=lambda a: a["score"])
        return {**best, "per_passage": per_passage}

    def _answer(self, entry: dict[str, Any]) -> dict[str, Any]:
        cands = entry["candidates"]
        if not cands:  # không có span hợp lệ nào → null
            return {"text": "", "score": None, "start_char": None, "end_char": None,
                    "is_null": True, "null_score": entry["null_score"], "null_odds": None,
                    "candidates": []}
        best = cands[0]
        null_odds = entry["null_score"] - best["score"]
        is_null = null_odds > self.null_threshold
        return {
            "text": "" if is_null else best["text"],
            "score": best["score"],
            "start_char": None if is_null else best["start_char"],
            "end_char": None if is_null else best["end_char"],
            "is_null": is_null,
            "null_score": entry["null_score"],
            "null_odds": null_odds,
            "candidates": cands,
        }


def load_null_threshold_from_results(results_path: str | Path) -> float:
    """Đọc τ đã tune trên val từ `results/qa/<exp_id>.json` (dùng cho checkpoint cũ chưa có
    `null_threshold.json`, vd. E1.1)."""
    result = json.loads(Path(results_path).read_text(encoding="utf-8"))
    return float(result["null_threshold"])
