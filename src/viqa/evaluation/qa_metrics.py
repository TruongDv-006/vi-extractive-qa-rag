"""Metric cho Extractive QA: EM, F1 theo âm tiết, tách HasAns/NoAns, ngưỡng null tốt nhất.

Task: T1-TV1-06 (TV1). Định nghĩa metric: docs/04 §2.1. Giao diện: docs/03 §5.8.

Quy ước:
- Mọi chuỗi được chuẩn hóa bằng `normalize_answer` trước khi so khớp (NFC, thống nhất dấu
  thanh, lowercase, bỏ dấu câu, gộp khoảng trắng). **Không bỏ dấu tiếng Việt.**
- Token là âm tiết, tức tách theo khoảng trắng sau chuẩn hóa.
- Câu không có đáp án có danh sách đáp án vàng là `[""]`: dự đoán rỗng thì EM = F1 = 1.
- Kết quả của `evaluate` ở thang 0–100, làm tròn 2 chữ số (docs/03 §3.10).
"""

from __future__ import annotations

import unicodedata
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

# Năm dấu thanh ở dạng NFD (combining): huyền, sắc, ngã, hỏi, nặng.
_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}
# Các vần mà kiểu "cũ" và kiểu "mới" đặt dấu thanh khác nhau khi không có phụ âm cuối:
# cũ "hòa, khỏe, thủy" — mới "hoà, khoẻ, thuỷ". Nhóm thống nhất về kiểu cũ (docs/04 §2.1).
_OLD_STYLE_CLUSTERS = ("oa", "oe", "uy")


def _normalize_tone_syllable(syllable: str) -> str:
    """Đưa dấu thanh của một âm tiết về kiểu cũ ("hoà" → "hòa", "thuỷ" → "thủy").

    Chỉ xử lý âm tiết kết thúc bằng oa/oe/uy (không có phụ âm cuối). Trường hợp biên:
    "quy" (vd. "quý") giữ nguyên vì "u" thuộc phụ âm đầu "qu", dấu luôn nằm trên "y".
    Các âm tiết khác trả về nguyên vẹn.
    """
    decomposed = unicodedata.normalize("NFD", syllable)
    tones = [ch for ch in decomposed if ch in _TONE_MARKS]
    if len(tones) != 1:
        return syllable
    base = unicodedata.normalize("NFC", "".join(ch for ch in decomposed if ch not in _TONE_MARKS))
    lower = base.lower()
    if not lower.endswith(_OLD_STYLE_CLUSTERS) or lower.endswith("quy"):
        return syllable
    i = len(base) - 2  # vị trí nguyên âm đầu của cụm oa/oe/uy
    toned = unicodedata.normalize("NFC", unicodedata.normalize("NFD", base[i]) + tones[0])
    return base[:i] + toned + base[i + 1 :]


def _normalize_for_match(text: str) -> str:
    """Chuẩn hóa chuỗi để so khớp: NFC → dấu thanh → lowercase → bỏ dấu câu → gộp khoảng trắng.

    Chưa thay bằng `viqa.text.normalize_for_match` (TV2) vì hai hàm cho kết quả khác nhau:
    - Bản của TV2 đổi chuỗi con "oà", "uý"... ở mọi vị trí, nên làm hỏng cả âm tiết có phụ âm
      cuối hoặc có "qu" ("Hoàng" → "hòang", "khoảng" → "khỏang", "quý" → "qúy").
    - Bản của TV2 thay dấu câu bằng khoảng trắng ("1.000" → "1 000", thành 2 token), còn ở đây
      xóa hẳn ("1000") theo docs/04 §2.1.
    Khi TV2 sửa được hai điểm trên thì đổi sang dùng chung, và kiểm tra EM/F1 của E1.x không đổi.
    """
    text = unicodedata.normalize("NFC", text).lower()
    # Bỏ dấu câu (P*), ký hiệu (S*: $, %, “ ”...) và ký tự ẩn (Cf: zero-width...). Giống SQuAD,
    # ta xóa hẳn ký tự thay vì thay bằng khoảng trắng, nên "1.000" → "1000".
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] not in "PS" and
                   unicodedata.category(ch) != "Cf")
    return " ".join(_normalize_tone_syllable(tok) for tok in text.split())


def normalize_answer(text: str) -> str:
    """Chuẩn hóa đáp án dùng chung cho mọi metric (QA, RAG)."""
    return _normalize_for_match(text)


def _golds_of(record: Mapping[str, Any]) -> list[str]:
    """Lấy danh sách đáp án vàng của một bản ghi schema 3.1; câu không đáp án → `[""]`."""
    texts = (record.get("answers") or {}).get("text") or []
    texts = [t for t in texts if normalize_answer(t)]
    if record.get("is_impossible") or not texts:
        return [""]
    return texts


def exact_match(prediction: str, golds: list[str]) -> float:
    """EM = 1 nếu dự đoán (đã chuẩn hóa) trùng với ít nhất một đáp án vàng, ngược lại 0."""
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def _f1_single(prediction: str, gold: str) -> float:
    """F1 bag-of-tokens giữa một dự đoán và một đáp án (token = âm tiết)."""
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks or not gold_toks:
        # Một trong hai rỗng: chỉ đúng khi cả hai cùng rỗng (câu không có đáp án).
        return float(pred_toks == gold_toks)
    common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_toks)
    recall = common / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def f1_score(prediction: str, golds: list[str]) -> float:
    """F1 = max qua các đáp án vàng của 2PR/(P+R)."""
    return max(_f1_single(prediction, g) for g in golds)


def _to_pred_dict(predictions: Mapping[str, str] | Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Nhận `{qid: text}` (docs/03 §3.6) hoặc list `{"qid", "text"}` và trả về dict."""
    if isinstance(predictions, Mapping):
        return {str(k): v or "" for k, v in predictions.items()}
    return {str(p["qid"]): p.get("text") or "" for p in predictions}


def per_example_scores(
    predictions: Mapping[str, str] | Iterable[Mapping[str, Any]],
    references: list[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Điểm theo từng câu: `{qid: {"exact", "f1", "has_ans", "pred"}}`.

    Câu không có trong `predictions` được coi là dự đoán rỗng (kèm cảnh báo).
    Dùng cho bootstrap CI và phân tích lỗi.
    """
    preds = _to_pred_dict(predictions)
    missing = [r["qid"] for r in references if r["qid"] not in preds]
    if missing:
        warnings.warn(
            f"{len(missing)} câu không có dự đoán, coi là rỗng (vd. {missing[:3]})", stacklevel=2
        )
    out: dict[str, dict[str, Any]] = {}
    for ref in references:
        qid = ref["qid"]
        golds = _golds_of(ref)
        pred = preds.get(qid, "")
        out[qid] = {
            "exact": exact_match(pred, golds),
            "f1": f1_score(pred, golds),
            "has_ans": golds != [""],
            "pred": pred,
        }
    return out


def find_best_threshold(
    null_odds: Mapping[str, float],
    scores: Mapping[str, float],
    has_ans: Mapping[str, bool],
    preds: Mapping[str, str],
) -> tuple[float, float]:
    """Tìm ngưỡng τ cho điểm trung bình lớn nhất (cách làm của script SQuAD v2).

    Quy tắc dự đoán: trả rỗng nếu `null_odds[qid] > τ`, ngược lại giữ `preds[qid]`.
    Ý tưởng: bắt đầu từ trạng thái "mọi câu đều trả rỗng" (τ rất nhỏ; điểm = số câu NoAns),
    rồi lần lượt "mở" từng câu theo null_odds tăng dần (tức nâng τ lên bằng null_odds của
    câu đó). Khi mở câu qid, tổng điểm thay đổi một lượng `diff`:
      - câu có đáp án: +scores[qid] (trước đó rỗng nên được 0);
      - câu không đáp án: −1 nếu dự đoán không rỗng (mất điểm), 0 nếu dự đoán rỗng.
    Ghi lại τ = null_odds[qid] mỗi khi tổng điểm vượt kỷ lục. Độ phức tạp O(n log n).

    Trả về (điểm tốt nhất ở thang 0–100, τ tốt nhất). Câu thiếu null_odds bị bỏ qua khi quét.
    """
    # Adapted from https://rajpurkar.github.io/SQuAD-explorer/ (evaluate-v2.0.py,
    # hàm find_best_thresh); viết lại theo cách của nhóm.
    n = len(scores)
    if n == 0:
        return 0.0, 0.0
    ordered = sorted((q for q in scores if q in null_odds), key=lambda q: null_odds[q])
    cur = best = float(sum(1 for q in scores if not has_ans[q]))
    # τ của trạng thái "mọi câu đều trả rỗng" phải nhỏ hơn MỌI null_odds (khác script SQuAD
    # gốc dùng 0, vì τ = 0 vẫn "mở" các câu có null_odds âm nên không tái tạo đúng điểm này).
    best_thresh = null_odds[ordered[0]] - 1.0 if ordered else 0.0
    for qid in ordered:
        if has_ans[qid]:
            diff = scores[qid]
        else:
            diff = -1.0 if normalize_answer(preds.get(qid, "")) else 0.0
        cur += diff
        if cur > best:
            best, best_thresh = cur, null_odds[qid]
    return 100.0 * best / n, best_thresh


def _mean100(values: list[float]) -> float:
    """Trung bình ở thang 0–100, làm tròn 2 chữ số; danh sách rỗng → 0."""
    return round(100.0 * sum(values) / len(values), 2) if values else 0.0


def evaluate(
    predictions: Mapping[str, str] | Iterable[Mapping[str, Any]],
    references: list[Mapping[str, Any]],
    null_odds: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Tính EM/F1 tổng và tách HasAns/NoAns; tìm ngưỡng null tốt nhất nếu có `null_odds`.

    Args:
        predictions: `{qid: text}` hoặc list `{"qid", "text"}`; `""` nghĩa là không có đáp án.
        references: bản ghi theo schema docs/03 §3.1.
        null_odds: `{qid: null_score − best_non_null_score}` (tùy chọn).
    """
    per_ex = per_example_scores(predictions, references)
    has = [s for s in per_ex.values() if s["has_ans"]]
    no = [s for s in per_ex.values() if not s["has_ans"]]
    result: dict[str, float] = {
        "exact": _mean100([s["exact"] for s in per_ex.values()]),
        "f1": _mean100([s["f1"] for s in per_ex.values()]),
        "total": len(per_ex),
        "HasAns_exact": _mean100([s["exact"] for s in has]),
        "HasAns_f1": _mean100([s["f1"] for s in has]),
        "HasAns_total": len(has),
        "NoAns_exact": _mean100([s["exact"] for s in no]),
        "NoAns_f1": _mean100([s["f1"] for s in no]),
        "NoAns_total": len(no),
    }
    if null_odds is not None:
        has_ans = {q: s["has_ans"] for q, s in per_ex.items()}
        preds = {q: s["pred"] for q, s in per_ex.items()}
        for name in ("exact", "f1"):
            scores = {q: s[name] for q, s in per_ex.items()}
            best, thresh = find_best_threshold(null_odds, scores, has_ans, preds)
            result[f"best_{name}"] = round(best, 2)
            result[f"best_{name}_thresh"] = thresh
    return result
