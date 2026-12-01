"""Phân tích lỗi Extractive QA: loại câu hỏi, nhóm độ dài, ma trận HasAns/NoAns, ví dụ lỗi.

Task: T3-TV1-03 (TV1). Đặc tả: docs/modules/07 §4.5, docs/modules/03 §7 (mục "Lỗi").

Đầu vào là dự đoán `{qid: text}` (docs/03 §3.6) và bản ghi tham chiếu schema 3.1. Điểm từng câu
lấy từ `qa_metrics.per_example_scores`, nên EM/F1 ở đây khớp đúng với số trong file kết quả.

Quy ước:
- Độ dài tính theo **âm tiết** (tách khoảng trắng), cùng đơn vị với F1. Độ dài đáp án dùng đáp
  án vàng đầu tiên, sau `normalize_answer`; chỉ có nghĩa với câu có đáp án.
- Nhóm độ dài là nửa khoảng `[lo, hi)`; `bucket_label` ghi rõ biên để bảng không bị hiểu nhầm.
- Mọi tỉ lệ ở thang 0–100, 2 chữ số thập phân (docs/03 §3.10).
- Ví dụ lỗi chứa câu hỏi và ngữ cảnh ViQuAD thật, giấy phép không cho phân phối lại, nên chỉ ghi
  vào `outputs/` (không commit). `results/` chỉ chứa số tổng hợp.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from viqa.evaluation.qa_metrics import normalize_answer, per_example_scores

# Luật phân loại câu hỏi theo từ để hỏi. Thứ tự là độ ưu tiên: câu có nhiều từ để hỏi lấy loại
# đứng trước. Cụm dài phải đứng trước cụm ngắn chứa nó: "như thế nào" (HOW) và "năm nào" (TIME)
# trước "nào" (WHAT); "năm bao nhiêu" (TIME) trước "bao nhiêu" (NUMBER), còn "bao nhiêu năm" là
# khoảng thời gian nên vẫn là NUMBER. Mẫu viết ở dạng đã qua `normalize_answer`.
QUESTION_TYPE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("WHY", ("tại sao", "vì sao", "lý do", "nguyên nhân", "do đâu")),
    ("HOW", ("như thế nào", "thế nào", "ra sao", "bằng cách nào", "cách nào", "làm sao")),
    ("TIME", ("khi nào", "bao giờ", "lúc nào", "năm nào", "năm bao nhiêu", "thời gian nào",
              "thời điểm nào", "ngày nào", "tháng nào", "thế kỷ nào", "mấy giờ", "giai đoạn nào")),
    ("NUMBER", ("bao nhiêu", "mấy")),
    ("LOCATION", ("ở đâu", "nơi nào", "chỗ nào", "đâu")),
    ("PERSON", ("ai",)),
    ("WHAT", ("gì", "nào")),
)
QUESTION_TYPES = tuple(t for t, _ in QUESTION_TYPE_RULES) + ("OTHER",)

# Biên nhóm mặc định (âm tiết). Đáp án ViQuAD phần lớn 1–10 âm tiết; ngữ cảnh 100–300 âm tiết.
ANSWER_LENGTH_EDGES = (2, 4, 7, 11, 21)
CONTEXT_LENGTH_EDGES = (100, 150, 200, 300)

# Kết cục của từng câu (ma trận HasAns/NoAns chi tiết hơn).
OUTCOMES = (
    "exact",         # HasAns, EM = 1
    "partial",       # HasAns, trả lời có trùng một phần (0 < F1, EM = 0): lỗi biên span
    "wrong_span",    # HasAns, trả lời nhưng F1 = 0: chọn sai chỗ
    "false_empty",   # HasAns nhưng trả rỗng: từ chối sai (τ quá cao hoặc null score lớn)
    "hallucinated",  # NoAns nhưng vẫn trả lời: "trả lời bừa"
    "correct_empty", # NoAns và trả rỗng: đúng
)
ERROR_OUTCOMES = ("partial", "wrong_span", "false_empty", "hallucinated")


def _syllables(text: str) -> list[str]:
    return normalize_answer(text).split()


def question_type(question: str) -> str:
    """Loại câu hỏi theo từ để hỏi, khớp theo **cả âm tiết** (không nhầm "ai" trong "hai").

    Câu hỏi được chuẩn hóa như đáp án (lowercase, bỏ dấu câu, thống nhất dấu thanh) rồi tách âm
    tiết; một mẫu khớp khi dãy âm tiết của nó xuất hiện liên tiếp. Không khớp mẫu nào → OTHER
    (thường là câu hỏi Yes/No hoặc câu mệnh lệnh "Nêu ...", "Kể tên ...").
    """
    syl = _syllables(question)
    for qtype, patterns in QUESTION_TYPE_RULES:
        for pattern in patterns:
            pat = pattern.split()
            n = len(pat)
            if any(syl[i : i + n] == pat for i in range(len(syl) - n + 1)):
                return qtype
    return "OTHER"


def bucket_label(value: float, edges: Sequence[float]) -> str:
    """Nhãn nhóm của `value` theo các biên tăng dần `edges` (nửa khoảng `[lo, hi)`).

    Với edges = (2, 4): 1 → "<2", 2 → "[2, 4)", 3 → "[2, 4)", 4 → "≥4".
    """
    if not edges or any(a >= b for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError(f"edges phải khác rỗng và tăng ngặt: {edges}")
    if value < edges[0]:
        return f"<{edges[0]}"
    for lo, hi in zip(edges, edges[1:], strict=False):
        if lo <= value < hi:
            return f"[{lo}, {hi})"
    return f"≥{edges[-1]}"


def bucket_order(edges: Sequence[float]) -> list[str]:
    """Thứ tự các nhãn nhóm từ nhỏ đến lớn, để in bảng đúng thứ tự."""
    inner = [f"[{lo}, {hi})" for lo, hi in zip(edges, edges[1:], strict=False)]
    return [f"<{edges[0]}", *inner, f"≥{edges[-1]}"]


def bucketize(values: Iterable[float], edges: Sequence[float]) -> list[str]:
    """Nhãn nhóm cho từng giá trị (xem `bucket_label`)."""
    return [bucket_label(v, edges) for v in values]


def outcome_of(has_ans: bool, pred: str, exact: float, f1: float) -> str:
    """Kết cục của một câu, một trong `OUTCOMES`."""
    answered = bool(normalize_answer(pred))
    if has_ans:
        if not answered:
            return "false_empty"
        if exact == 1.0:
            return "exact"
        return "partial" if f1 > 0 else "wrong_span"
    return "hallucinated" if answered else "correct_empty"


def build_rows(
    predictions: Mapping[str, str] | Iterable[Mapping[str, Any]],
    references: list[Mapping[str, Any]],
    *,
    answer_edges: Sequence[float] = ANSWER_LENGTH_EDGES,
    context_edges: Sequence[float] = CONTEXT_LENGTH_EDGES,
) -> list[dict[str, Any]]:
    """Một dòng cho mỗi câu: điểm, loại câu hỏi, nhóm độ dài, kết cục, kèm văn bản để xem lỗi."""
    scores = per_example_scores(predictions, references)
    rows = []
    for ref in references:
        s = scores[ref["qid"]]
        golds = [t for t in (ref.get("answers") or {}).get("text") or [] if normalize_answer(t)]
        has_ans = bool(s["has_ans"])
        answer_len = len(_syllables(golds[0])) if has_ans and golds else None
        context_len = len(ref.get("context", "").split())
        rows.append({
            "qid": ref["qid"],
            "title": ref.get("title", ""),
            "question": ref.get("question", ""),
            "context": ref.get("context", ""),
            "golds": golds,
            "pred": s["pred"],
            "has_ans": has_ans,
            "exact": s["exact"],
            "f1": s["f1"],
            "question_type": question_type(ref.get("question", "")),
            "answer_len": answer_len,
            "answer_len_bucket": bucket_label(answer_len, answer_edges) if has_ans else "NoAns",
            "context_len": context_len,
            "context_len_bucket": bucket_label(context_len, context_edges),
            "outcome": outcome_of(has_ans, s["pred"], s["exact"], s["f1"]),
        })
    return rows


def _pct(values: list[float]) -> float:
    return round(100.0 * sum(values) / len(values), 2) if values else 0.0


def breakdown(
    rows: list[Mapping[str, Any]], by: str, order: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """Bảng EM/F1 theo nhóm `by` (vd. "question_type", "answer_len_bucket").

    Mỗi nhóm: số câu, tỉ trọng, EM, F1, và số câu HasAns/NoAns (vì NoAns kéo F1 lên hoặc xuống
    rất mạnh, đọc F1 theo nhóm phải xem kèm tỉ lệ NoAns). Nhóm sắp theo `order` nếu có, các nhóm
    không có trong `order` xếp cuối theo tên; nhóm rỗng không xuất hiện.
    """
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[by]), []).append(row)
    rank = {g: i for i, g in enumerate(order or [])}
    keys = sorted(groups, key=lambda g: (rank.get(g, len(rank)), g))
    total = len(rows)
    return [
        {
            "group": g,
            "n": len(groups[g]),
            "share": round(100.0 * len(groups[g]) / total, 2),
            "n_has_ans": sum(bool(r["has_ans"]) for r in groups[g]),
            "n_no_ans": sum(not r["has_ans"] for r in groups[g]),
            "exact": _pct([r["exact"] for r in groups[g]]),
            "f1": _pct([r["f1"] for r in groups[g]]),
        }
        for g in keys
    ]


def qa_confusion(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Ma trận HasAns/NoAns (vàng × dự đoán có trả lời hay rỗng) và đếm theo `OUTCOMES`.

    - `matrix[gold][pred]` với gold ∈ {HasAns, NoAns}, pred ∈ {answer, empty}.
    - `outcomes`: số câu và tỉ lệ (trên tổng số câu) cho từng kết cục.
    - `empty_precision`/`empty_recall`: coi "trả rỗng" là dự đoán NoAns; cho biết τ nghiêng về
      phía từ chối quá nhiều (precision cao, recall thấp) hay quá ít.
    """
    matrix = {"HasAns": {"answer": 0, "empty": 0}, "NoAns": {"answer": 0, "empty": 0}}
    counts = dict.fromkeys(OUTCOMES, 0)
    for row in rows:
        counts[row["outcome"]] += 1
        gold = "HasAns" if row["has_ans"] else "NoAns"
        pred = "empty" if row["outcome"] in ("false_empty", "correct_empty") else "answer"
        matrix[gold][pred] += 1
    total = len(rows)
    tp = matrix["NoAns"]["empty"]
    pred_empty = tp + matrix["HasAns"]["empty"]
    gold_noans = tp + matrix["NoAns"]["answer"]
    return {
        "matrix": matrix,
        "outcomes": {
            k: {"n": v, "pct": round(100.0 * v / total, 2) if total else 0.0}
            for k, v in counts.items()
        },
        "empty_precision": round(100.0 * tp / pred_empty, 2) if pred_empty else 0.0,
        "empty_recall": round(100.0 * tp / gold_noans, 2) if gold_noans else 0.0,
    }


def select_failures(
    rows: list[Mapping[str, Any]], n: int = 10, seed: int = 42
) -> list[Mapping[str, Any]]:
    """Chọn `n` ví dụ lỗi, chia đều cho các loại lỗi trong `ERROR_OUTCOMES` (lấy vòng tròn).

    Lấy ngẫu nhiên có seed trong từng loại để không chỉ thấy các câu đầu file (thường cùng một
    bài). Loại nào hết ví dụ thì nhường suất cho loại còn lại. Kết quả xác định theo seed.
    """
    rng = random.Random(seed)
    pools = {}
    for outcome in ERROR_OUTCOMES:
        pool = [r for r in rows if r["outcome"] == outcome]
        rng.shuffle(pool)
        pools[outcome] = pool
    chosen: list[Mapping[str, Any]] = []
    while len(chosen) < n and any(pools.values()):
        for outcome in ERROR_OUTCOMES:
            if pools[outcome] and len(chosen) < n:
                chosen.append(pools[outcome].pop())
    return chosen


def context_snippet(context: str, anchor: str, width: int = 150) -> str:
    """Đoạn ngữ cảnh quanh `anchor` (đáp án vàng hoặc dự đoán), để đọc lỗi mà không in cả đoạn."""
    pos = context.find(anchor) if anchor else -1
    if pos < 0:
        return context[: 2 * width] + ("…" if len(context) > 2 * width else "")
    start, end = max(0, pos - width), min(len(context), pos + len(anchor) + width)
    return ("…" if start else "") + context[start:end] + ("…" if end < len(context) else "")


def analyze(
    predictions: Mapping[str, str] | Iterable[Mapping[str, Any]],
    references: list[Mapping[str, Any]],
    *,
    answer_edges: Sequence[float] = ANSWER_LENGTH_EDGES,
    context_edges: Sequence[float] = CONTEXT_LENGTH_EDGES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Chạy toàn bộ phân tích. Trả `(summary, rows)`.

    `summary` chỉ có số tổng hợp (an toàn để commit vào results/); `rows` có văn bản gốc, chỉ
    dùng để xuất ví dụ lỗi vào outputs/.
    Bảng theo độ dài đáp án chỉ tính trên câu HasAns (NoAns không có đáp án).
    """
    rows = build_rows(
        predictions, references, answer_edges=answer_edges, context_edges=context_edges
    )
    has_ans_rows = [r for r in rows if r["has_ans"]]
    summary = {
        "n": len(rows),
        "n_has_ans": len(has_ans_rows),
        "n_no_ans": len(rows) - len(has_ans_rows),
        "exact": _pct([r["exact"] for r in rows]),
        "f1": _pct([r["f1"] for r in rows]),
        "confusion": qa_confusion(rows),
        "by_question_type": breakdown(rows, "question_type", QUESTION_TYPES),
        "by_question_type_has_ans": breakdown(has_ans_rows, "question_type", QUESTION_TYPES),
        "by_answer_length": breakdown(
            has_ans_rows, "answer_len_bucket", bucket_order(answer_edges)
        ),
        "by_context_length": breakdown(rows, "context_len_bucket", bucket_order(context_edges)),
        "answer_length_edges": list(answer_edges),
        "context_length_edges": list(context_edges),
        "length_unit": "syllable",
    }
    return summary, rows
