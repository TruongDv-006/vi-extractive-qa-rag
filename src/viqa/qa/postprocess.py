"""Hậu xử lý Extractive QA: logits của các feature → n-best span và câu trả lời cho mỗi câu hỏi.

Task: T1-TV1-07 (bản tối thiểu), T2-TV1-02 (n-best ra file, áp ngưỡng τ đã tune).
Đặc tả: docs/modules/03-extractive-qa.md §5.5.

Thuật toán cho một câu hỏi (có thể có nhiều feature/cửa sổ):
1. Với mỗi feature: lấy top-`n_best` chỉ số start và top-`n_best` chỉ số end. Giữ cặp hợp lệ:
   cả hai token thuộc ngữ cảnh (offset khác None), end ≥ start, độ dài ≤ `max_answer_tokens`.
   Điểm của span = start_logit + end_logit.
2. Gộp ứng viên của MỌI feature, khử trùng theo vị trí ký tự (hai cửa sổ chồng lấn có thể cho
   cùng một span; giữ điểm cao hơn), sắp giảm dần và giữ `n_best` ứng viên → danh sách n-best.
3. Null score = min qua các feature của (start_logit[CLS] + end_logit[CLS]). Lấy min vì chỉ
   cần MỘT cửa sổ "tin" rằng có đáp án là đủ.
4. null_odds = null_score − điểm ứng viên tốt nhất. Nếu null_odds > τ thì trả "" (không có
   đáp án). τ được tune trên val (`qa_metrics.find_best_threshold`) rồi dùng nguyên cho test.

Tách bước 1–3 (`collect_nbest`) khỏi bước 4 (`apply_null_threshold`) để chỉ phải chạy model
một lần: tune τ trên val chỉ cần áp lại ngưỡng lên n-best đã có, không cần dự đoán lại.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from viqa.evaluation.qa_metrics import evaluate
from viqa.qa.preprocess import CLS_INDEX

NO_SPAN_ODDS = 1e9  # null_odds khi không có span hợp lệ: luôn trả rỗng với mọi ngưỡng hợp lý


def collect_nbest(
    examples: list[dict],
    features: dict[str, list],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    n_best: int = 20,
    max_answer_tokens: int = 30,
) -> dict[str, dict[str, Any]]:
    """Trả `{qid: {"candidates": [...], "null_score": float}}`, chưa áp ngưỡng.

    Mỗi ứng viên là `{"text", "score", "start_char", "end_char"}` (docs/03 §3.6), sắp xếp theo
    `score` giảm dần, tối đa `n_best` ứng viên. `features` là đầu ra của `prepare_eval_features`
    (cần `example_id`, `offset_mapping`); `start_logits`/`end_logits` có shape
    (số feature, max_length), cùng thứ tự với features.
    """
    feats_of: dict[str, list[int]] = defaultdict(list)
    for i, qid in enumerate(features["example_id"]):
        feats_of[qid].append(i)

    nbest: dict[str, dict[str, Any]] = {}
    for ex in examples:
        qid = ex["qid"]
        null_score = np.inf
        by_span: dict[tuple[int, int], float] = {}  # (start_char, end_char) → điểm cao nhất
        for i in feats_of.get(qid, []):
            s_log, e_log = start_logits[i], end_logits[i]
            null_score = min(null_score, float(s_log[CLS_INDEX] + e_log[CLS_INDEX]))
            for span, score in _feature_spans(features["offset_mapping"][i], s_log, e_log,
                                              n_best, max_answer_tokens):
                if score > by_span.get(span, -np.inf):
                    by_span[span] = score
        top = sorted(by_span.items(), key=lambda kv: kv[1], reverse=True)[:n_best]
        nbest[qid] = {
            "candidates": [
                {"text": ex["context"][s:e], "score": score, "start_char": s, "end_char": e}
                for (s, e), score in top
            ],
            # Không có feature nào (không xảy ra với preprocess của nhóm) → coi null rất mạnh.
            "null_score": float(null_score) if null_score != np.inf else NO_SPAN_ODDS,
        }
    return nbest


def apply_null_threshold(
    nbest: dict[str, dict[str, Any]], null_threshold: float = 0.0
) -> tuple[dict[str, str], dict[str, float]]:
    """Từ n-best → `(predictions, null_odds)`: `{qid: text}` và `{qid: null_odds}` (docs/03 §3.6).

    Trả `""` khi `null_odds > null_threshold`. Câu không có ứng viên hợp lệ nào (hiếm) có
    null_odds = `NO_SPAN_ODDS` (số hữu hạn rất lớn thay cho inf để file JSON hợp lệ).
    """
    predictions: dict[str, str] = {}
    null_odds: dict[str, float] = {}
    for qid, entry in nbest.items():
        cands = entry["candidates"]
        if not cands:
            predictions[qid], null_odds[qid] = "", NO_SPAN_ODDS
            continue
        odds = float(entry["null_score"] - cands[0]["score"])
        null_odds[qid] = odds
        predictions[qid] = "" if odds > null_threshold else cands[0]["text"]
    return predictions, null_odds


def postprocess_predictions(
    examples: list[dict],
    features: dict[str, list],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    n_best: int = 20,
    max_answer_tokens: int = 30,
    null_threshold: float = 0.0,
) -> tuple[dict[str, str], dict[str, float]]:
    """Gói gọn `collect_nbest` + `apply_null_threshold`; trả `(predictions, null_odds)`."""
    nbest = collect_nbest(examples, features, start_logits, end_logits, n_best,
                          max_answer_tokens)
    return apply_null_threshold(nbest, null_threshold)


def tune_null_threshold(
    nbest: dict[str, dict[str, Any]], references: list[dict]
) -> dict[str, float]:
    """Tìm τ tốt nhất trên `references` (CHỈ gọi với val). Trả `best_exact`, `best_f1` và τ.

    Lưu ý: `find_best_threshold` cần điểm của span tốt nhất **chưa áp ngưỡng** (khi "mở" một
    câu HasAns thì được điểm của span đó). Nếu đưa dự đoán đã áp τ = 0, các câu HasAns đang
    bị trả rỗng sẽ được tính 0 điểm khi mở, nên τ tìm được bị lệch. Vì vậy ở đây áp τ = +∞
    (luôn trả span tốt nhất) rồi mới quét ngưỡng.
    """
    open_preds, null_odds = apply_null_threshold(nbest, math.inf)
    metrics = evaluate(open_preds, references, null_odds)
    return {k: metrics[k] for k in ("best_exact", "best_exact_thresh", "best_f1",
                                    "best_f1_thresh")}


def nbest_records(nbest: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Đổi n-best sang các dòng của `nbest_{split}.jsonl`: `{"qid", "null_score", "candidates"}`."""
    return [{"qid": qid, **entry} for qid, entry in nbest.items()]


def _feature_spans(
    offsets: list[Any],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    n_best: int,
    max_answer_tokens: int,
) -> list[tuple[tuple[int, int], float]]:
    """Các span hợp lệ trong một feature: `[((start_char, end_char), score), ...]`."""
    # argsort giảm dần, lấy n_best chỉ số có logit cao nhất.
    start_idx = np.argsort(start_logits)[::-1][:n_best]
    end_idx = np.argsort(end_logits)[::-1][:n_best]
    spans = []
    for s in start_idx:
        if s >= len(offsets) or offsets[s] is None:  # token ngoài ngữ cảnh
            continue
        for e in end_idx:
            if e >= len(offsets) or offsets[e] is None:
                continue
            if e < s or e - s + 1 > max_answer_tokens:
                continue
            span = (int(offsets[s][0]), int(offsets[e][1]))
            spans.append((span, float(start_logits[s] + end_logits[e])))
    return spans
