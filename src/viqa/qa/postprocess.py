"""Hậu xử lý Extractive QA: logits của các feature → câu trả lời (chuỗi) cho mỗi câu hỏi.

Task: T1-TV1-07 (bản tối thiểu cho smoke E1.0). Bản đầy đủ (n-best ra file, tune τ) ở
T2-TV1-02. Đặc tả: docs/modules/03-extractive-qa.md §5.5.

Thuật toán cho một câu hỏi (có thể có nhiều feature/cửa sổ):
1. Với mỗi feature: lấy top-`n_best` chỉ số start và top-`n_best` chỉ số end. Giữ cặp hợp lệ:
   cả hai token thuộc ngữ cảnh (offset khác None), end ≥ start, độ dài ≤ `max_answer_tokens`.
   Điểm của span = start_logit + end_logit.
2. Span tốt nhất = span có điểm cao nhất qua MỌI feature của câu hỏi.
3. Null score = min qua các feature của (start_logit[CLS] + end_logit[CLS]). Lấy min vì chỉ
   cần MỘT cửa sổ "tin" rằng có đáp án là đủ.
4. null_odds = null_score − best_score. Nếu null_odds > τ thì trả "" (không có đáp án).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from viqa.qa.preprocess import CLS_INDEX

NO_SPAN_ODDS = 1e9  # null_odds khi không có span hợp lệ: luôn trả rỗng với mọi ngưỡng hợp lý


def postprocess_predictions(
    examples: list[dict],
    features: dict[str, list],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    n_best: int = 20,
    max_answer_tokens: int = 30,
    null_threshold: float = 0.0,
) -> tuple[dict[str, str], dict[str, float]]:
    """Trả `(predictions, null_odds)`: `{qid: text}` và `{qid: null_odds}` (docs/03 §3.6).

    `features` là đầu ra của `prepare_eval_features` (cần `example_id`, `offset_mapping`);
    `start_logits`/`end_logits` có shape (số feature, max_length), cùng thứ tự với features.
    """
    feats_of: dict[str, list[int]] = defaultdict(list)
    for i, qid in enumerate(features["example_id"]):
        feats_of[qid].append(i)

    predictions: dict[str, str] = {}
    null_odds: dict[str, float] = {}
    for ex in examples:
        qid = ex["qid"]
        best_text, best_score, null_score = "", -np.inf, np.inf
        for i in feats_of.get(qid, []):
            s_log, e_log = start_logits[i], end_logits[i]
            offsets = features["offset_mapping"][i]
            null_score = min(null_score, float(s_log[CLS_INDEX] + e_log[CLS_INDEX]))
            text, score = _best_span(ex["context"], offsets, s_log, e_log, n_best,
                                     max_answer_tokens)
            if score > best_score:
                best_text, best_score = text, score

        if best_score == -np.inf:  # không có span hợp lệ nào (hiếm) → coi như không có đáp án
            # Dùng số hữu hạn rất lớn thay cho inf để file JSON hợp lệ.
            predictions[qid], null_odds[qid] = "", NO_SPAN_ODDS
            continue
        odds = null_score - best_score
        null_odds[qid] = float(odds)
        predictions[qid] = "" if odds > null_threshold else best_text
    return predictions, null_odds


def _best_span(
    context: str,
    offsets: list[Any],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    n_best: int,
    max_answer_tokens: int,
) -> tuple[str, float]:
    """Span hợp lệ có điểm cao nhất trong một feature; trả ("", -inf) nếu không có."""
    # argsort giảm dần, lấy n_best chỉ số có logit cao nhất.
    start_idx = np.argsort(start_logits)[::-1][:n_best]
    end_idx = np.argsort(end_logits)[::-1][:n_best]
    best_text, best_score = "", -np.inf
    for s in start_idx:
        if s >= len(offsets) or offsets[s] is None:  # token ngoài ngữ cảnh
            continue
        for e in end_idx:
            if e >= len(offsets) or offsets[e] is None:
                continue
            if e < s or e - s + 1 > max_answer_tokens:
                continue
            score = float(start_logits[s] + end_logits[e])
            if score > best_score:
                best_text = context[offsets[s][0] : offsets[e][1]]
                best_score = score
    return best_text, best_score
