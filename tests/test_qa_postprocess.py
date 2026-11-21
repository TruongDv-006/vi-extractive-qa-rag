"""Test cho viqa.qa.postprocess với logits và offset dựng tay (không cần tokenizer/model)."""

from __future__ import annotations

import numpy as np

from viqa.qa.postprocess import (
    NO_SPAN_ODDS,
    apply_null_threshold,
    collect_nbest,
    nbest_records,
    postprocess_predictions,
    tune_null_threshold,
)

CONTEXT = "Hà Nội là thủ đô của Việt Nam"
# Token: 0=<s>, 1..2 = câu hỏi (None), 3 = </s>, rồi ngữ cảnh "Hà","Nội","là","thủ","đô",...
CTX_OFFSETS = [(0, 2), (3, 6), (7, 9), (10, 13), (14, 16), (17, 20), (21, 25), (26, 29)]
OFFSETS = [None, None, None, None] + CTX_OFFSETS + [None]  # token cuối là </s>
T = len(OFFSETS)


def logits_with(peaks: dict[int, float], base: float = -5.0) -> np.ndarray:
    arr = np.full(T, base, dtype=np.float32)
    for i, v in peaks.items():
        arr[i] = v
    return arr


def run(start: np.ndarray, end: np.ndarray, threshold: float = 0.0, offsets=None, **kw):
    examples = [{"qid": "q1", "context": CONTEXT}]
    features = {"example_id": ["q1"], "offset_mapping": [offsets or OFFSETS]}
    return postprocess_predictions(examples, features, start[None], end[None],
                                   null_threshold=threshold, **kw)


def test_picks_best_span_in_context() -> None:
    # start ở "Hà" (token 4), end ở "Nội" (token 5) → "Hà Nội"
    preds, odds = run(logits_with({4: 5.0, 0: 1.0}), logits_with({5: 5.0, 0: 1.0}))
    assert preds["q1"] == "Hà Nội"
    assert np.isclose(odds["q1"], (1.0 + 1.0) - (5.0 + 5.0))


def test_null_when_cls_score_higher() -> None:
    preds, odds = run(logits_with({0: 6.0, 4: 1.0}), logits_with({0: 6.0, 5: 1.0}))
    assert preds["q1"] == ""
    assert odds["q1"] > 0


def test_threshold_controls_null_decision() -> None:
    # null_odds = 12 - 2 = 10: τ=0 → rỗng; τ=20 → vẫn trả span.
    start, end = logits_with({0: 6.0, 4: 1.0}), logits_with({0: 6.0, 5: 1.0})
    assert run(start, end, threshold=0.0)[0]["q1"] == ""
    assert run(start, end, threshold=20.0)[0]["q1"] == "Hà Nội"


def test_ignores_question_tokens_and_invalid_spans() -> None:
    # Logit cao nhất rơi vào token câu hỏi (1) → bỏ; end < start → bỏ.
    start = logits_with({1: 9.0, 9: 4.0, 4: 3.0})
    end = logits_with({2: 9.0, 6: 4.0, 7: 3.5})
    preds, _ = run(start, end)
    # (9, 6) và (9, 7) có end < start → bỏ; cặp hợp lệ tốt nhất là (4, 6) = 3 + 4 → "Hà Nội là".
    assert preds["q1"] == "Hà Nội là"


def test_max_answer_tokens() -> None:
    start, end = logits_with({4: 5.0}), logits_with({11: 5.0, 5: 1.0})
    assert run(start, end, max_answer_tokens=30)[0]["q1"] == CONTEXT[0:29]
    assert run(start, end, max_answer_tokens=2)[0]["q1"] == "Hà Nội"


def test_multiple_windows_take_best_span_and_min_null() -> None:
    examples = [{"qid": "q1", "context": CONTEXT}]
    features = {"example_id": ["q1", "q1"], "offset_mapping": [OFFSETS, OFFSETS]}
    # Cửa sổ 1: null mạnh, span yếu; cửa sổ 2: span "Việt Nam" mạnh, null yếu.
    s = np.stack([logits_with({0: 8.0, 4: 0.0}), logits_with({0: -2.0, 10: 6.0})])
    e = np.stack([logits_with({0: 8.0, 5: 0.0}), logits_with({0: -2.0, 11: 6.0})])
    preds, odds = postprocess_predictions(examples, features, s, e)
    assert preds["q1"] == "Việt Nam"
    assert np.isclose(odds["q1"], -4.0 - 12.0)  # null = min(16, -4); best = 12


def test_no_valid_span_returns_empty() -> None:
    no_ctx = [None] * T
    preds, odds = run(logits_with({4: 5.0}), logits_with({5: 5.0}), offsets=no_ctx)
    assert preds["q1"] == "" and odds["q1"] == NO_SPAN_ODDS


# ---------------------------------------------------------------- n-best (T2-TV1-02)
def nbest_of(start: np.ndarray, end: np.ndarray, **kw):
    examples = [{"qid": "q1", "context": CONTEXT}]
    features = {"example_id": ["q1"], "offset_mapping": [OFFSETS]}
    return collect_nbest(examples, features, start[None], end[None], **kw)["q1"]


def test_nbest_sorted_and_limited() -> None:
    start = logits_with({4: 5.0, 6: 3.0, 0: 1.0})
    end = logits_with({5: 5.0, 7: 2.0, 0: 1.0})
    entry = nbest_of(start, end, n_best=3)
    cands = entry["candidates"]
    assert len(cands) == 3
    assert [c["score"] for c in cands] == sorted((c["score"] for c in cands), reverse=True)
    assert cands[0] == {"text": "Hà Nội", "score": 10.0, "start_char": 0, "end_char": 6}
    assert entry["null_score"] == 2.0
    for c in cands:  # text luôn khớp vị trí ký tự trong ngữ cảnh gốc
        assert CONTEXT[c["start_char"] : c["end_char"]] == c["text"]


def test_nbest_dedupes_same_span_across_windows() -> None:
    # Hai cửa sổ chồng lấn cùng cho span "Hà Nội" → chỉ giữ một, với điểm cao hơn.
    examples = [{"qid": "q1", "context": CONTEXT}]
    features = {"example_id": ["q1", "q1"], "offset_mapping": [OFFSETS, OFFSETS]}
    s = np.stack([logits_with({4: 5.0}), logits_with({4: 3.0})])
    e = np.stack([logits_with({5: 5.0}), logits_with({5: 3.0})])
    cands = collect_nbest(examples, features, s, e)["q1"]["candidates"]
    spans = [(c["start_char"], c["end_char"]) for c in cands]
    assert len(spans) == len(set(spans))
    assert cands[0]["text"] == "Hà Nội" and cands[0]["score"] == 10.0


def test_apply_threshold_matches_postprocess() -> None:
    # Áp ngưỡng lên n-best có sẵn phải cho cùng kết quả với chạy lại toàn bộ hậu xử lý.
    start, end = logits_with({0: 6.0, 4: 1.0}), logits_with({0: 6.0, 5: 1.0})
    nbest = {"q1": nbest_of(start, end)}
    for tau in (0.0, 9.9, 10.1):
        assert apply_null_threshold(nbest, tau) == run(start, end, threshold=tau)
    assert apply_null_threshold(nbest, 9.9)[0]["q1"] == ""  # null_odds = 10 > 9,9
    assert apply_null_threshold(nbest, 10.1)[0]["q1"] == "Hà Nội"


def test_apply_threshold_without_candidates() -> None:
    preds, odds = apply_null_threshold({"q1": {"candidates": [], "null_score": 1.0}}, 1e6)
    assert preds["q1"] == "" and odds["q1"] == NO_SPAN_ODDS


def test_nbest_records_rows() -> None:
    rows = nbest_records({"q1": nbest_of(logits_with({4: 5.0}), logits_with({5: 5.0}))})
    assert rows[0]["qid"] == "q1" and set(rows[0]) == {"qid", "candidates", "null_score"}


def test_tune_threshold_uses_unthresholded_spans() -> None:
    # q1 có đáp án nhưng null_odds = 10 > 0 nên τ = 0 trả rỗng. Tune đúng phải "mở" q1 (τ = 10)
    # và đạt F1 100; nếu tune trên dự đoán đã áp τ = 0 thì q1 bị tính 0 điểm, τ sai.
    nbest = {"q1": nbest_of(logits_with({0: 6.0, 4: 1.0}), logits_with({0: 6.0, 5: 1.0}))}
    refs = [{"qid": "q1", "answers": {"text": ["Hà Nội"]}, "is_impossible": False}]
    best = tune_null_threshold(nbest, refs)
    assert best["best_f1"] == 100.0 and np.isclose(best["best_f1_thresh"], 10.0)
    assert apply_null_threshold(nbest, best["best_f1_thresh"])[0]["q1"] == "Hà Nội"


def test_tune_threshold_keeps_noans_empty() -> None:
    # q2 không có đáp án, null_odds âm (mô hình muốn trả lời) → τ tốt nhất phải < null_odds.
    nbest = {"q2": nbest_of(logits_with({0: 1.0, 4: 5.0}), logits_with({0: 1.0, 5: 5.0}))}
    refs = [{"qid": "q2", "answers": {"text": []}, "is_impossible": True}]
    best = tune_null_threshold(nbest, refs)
    assert best["best_f1"] == 100.0
    assert apply_null_threshold(nbest, best["best_f1_thresh"])[0]["q2"] == ""
