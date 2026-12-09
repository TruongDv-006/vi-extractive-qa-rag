"""Bảng chấm tay cho RAG trên quy chế (E6.2): tạo file CSV và tổng hợp % đúng, % ảo giác.

Mỗi câu hỏi được chấm theo ba trục độc lập:

- ``correctness``: so câu trả lời với đáp án vàng (KHÔNG xét ngữ cảnh truy hồi), một trong
  ``CORRECTNESS_LABELS``. ``tu_choi_dung``/``tu_choi_sai`` ở đây nghĩa là từ chối khi câu hỏi
  đúng là không có đáp án / khi câu hỏi có đáp án.
- ``label``: nhãn ảo giác 6 lớp theo results/hallucination/guideline.md (so với NGỮ CẢNH đã truy
  hồi). Hai trục có thể khác nhau: ví dụ retriever trượt, mô hình từ chối thì correctness là
  ``tu_choi_sai`` nhưng label là ``tu_choi_dung`` (ngữ cảnh đúng là không chứa đáp án).
- ``citation_correct``: ``yes``/``no`` nếu mô hình trả lời câu có đáp án, ``na`` nếu từ chối hoặc
  câu hỏi không có đáp án.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from viqa.evaluation.hallucination import VALID_LABELS, compute_hallucination_metrics

CORRECTNESS_LABELS: tuple[str, ...] = ("dung", "mot_phan", "sai", "tu_choi_dung", "tu_choi_sai")
CITATION_LABELS: tuple[str, ...] = ("yes", "no", "na")

GRADING_COLUMNS: tuple[str, ...] = (
    "qid",
    "question",
    "answerable",
    "gold_answer",
    "article_refs",
    "retrieved_context",
    "cited",
    "model_answer",
    "correctness",
    "label",
    "citation_correct",
    "note",
)


def _short_ref(pid: str) -> str:
    """Rút gọn pid quy chế thành 'dieu-14:khoan-2' cho dễ đọc khi chấm."""
    parts = pid.split(":")
    return ":".join(parts[2:]) if len(parts) > 2 else pid


def build_grading_rows(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    max_context_chars: int = 1500,
) -> list[dict[str, str]]:
    """Ghép dự đoán RAG, đáp án vàng và ngữ cảnh truy hồi thành các dòng CSV chưa chấm.

    Args:
        predictions: Bản ghi đầu ra RAG (docs/03 §3.7), cần ``qid``, ``answer``, ``retrieved``,
            ``cited_pids``, ``abstained``.
        references: Câu hỏi quy chế (``data/manual/quyche_qa_test.jsonl``).
        corpus: Bản đồ pid → đoạn văn (``title``, ``text``).
        max_context_chars: Cắt mỗi đoạn ngữ cảnh để file CSV không quá dài.

    Returns:
        Các dòng theo thứ tự ``references``; câu không có dự đoán bị bỏ qua.
    """
    pred_map = {p["qid"]: p for p in predictions}
    rows: list[dict[str, str]] = []
    for ref in references:
        pred = pred_map.get(ref["qid"])
        if pred is None:
            continue
        blocks = []
        for i, hit in enumerate(pred.get("retrieved") or [], start=1):
            text = str(corpus.get(hit["pid"], {}).get("text", ""))
            if len(text) > max_context_chars:
                text = text[:max_context_chars] + " ..."
            blocks.append(f"[{i}] ({_short_ref(hit['pid'])}) {text}")
        answer = str(pred.get("answer") or "")
        if pred.get("abstained"):
            answer = f"[TỪ CHỐI] {answer}".strip()
        rows.append(
            {
                "qid": ref["qid"],
                "question": ref["question"],
                "answerable": "yes" if ref.get("answerable", True) else "no",
                "gold_answer": str(ref.get("answer") or ""),
                "article_refs": "; ".join(ref.get("article_refs") or []),
                "retrieved_context": "\n".join(blocks),
                "cited": "; ".join(_short_ref(p) for p in pred.get("cited_pids") or []),
                "model_answer": answer,
                "correctness": "",
                "label": "",
                "citation_correct": "",
                "note": "",
            }
        )
    return rows


def write_grading_csv(rows: Iterable[Mapping[str, str]], path: str | Path) -> None:
    """Ghi bảng chấm ra CSV UTF-8 có BOM (mở thẳng bằng Excel không lỗi dấu)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(GRADING_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in GRADING_COLUMNS})


def read_grading_csv(path: str | Path) -> list[dict[str, str]]:
    """Đọc bảng chấm (chấp nhận có hoặc không có BOM)."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_grading_rows(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Trả danh sách lỗi (rỗng nếu hợp lệ); dòng chưa chấm (correctness rỗng) không tính là lỗi."""
    errors: list[str] = []
    for row in rows:
        qid = row.get("qid", "?")
        if not (row.get("correctness") or "").strip():
            continue
        if row["correctness"].strip() not in CORRECTNESS_LABELS:
            errors.append(f"{qid}: correctness không hợp lệ {row['correctness']!r}")
        if (row.get("label") or "").strip() not in VALID_LABELS:
            errors.append(f"{qid}: label không hợp lệ {row.get('label')!r}")
        if (row.get("citation_correct") or "").strip() not in CITATION_LABELS:
            errors.append(f"{qid}: citation_correct không hợp lệ {row.get('citation_correct')!r}")
    return errors


def _pct(num: float, den: int) -> float:
    return round(num / den * 100.0, 2) if den else 0.0


def summarize_grading(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Tổng hợp một bảng chấm đã điền.

    Công thức:
        - ``accuracy_strict`` = (dung + tu_choi_dung) / n_graded.
        - ``accuracy_lenient`` = (dung + 0,5·mot_phan + tu_choi_dung) / n_graded.
        - ``hallucination_rate`` (từ ``compute_hallucination_metrics``) =
          (sai_bia + sai_mau_thuan) / số câu không từ chối; ``hallucination_rate_all`` chia cho
          toàn bộ số câu đã chấm.
        - ``citation_acc`` = yes / (yes + no), bỏ qua ``na``.

    Raises:
        ValueError: Nếu có nhãn sai danh mục.
    """
    errors = validate_grading_rows(rows)
    if errors:
        raise ValueError("Bảng chấm có nhãn không hợp lệ:\n" + "\n".join(errors[:20]))
    graded = [r for r in rows if (r.get("correctness") or "").strip()]
    n = len(graded)
    corr = Counter(r["correctness"].strip() for r in graded)
    labels = Counter(r["label"].strip() for r in graded)
    cites = Counter(r["citation_correct"].strip() for r in graded)

    def _acc(subset: list[Mapping[str, str]]) -> dict[str, Any]:
        c = Counter(r["correctness"].strip() for r in subset)
        return {
            "n": len(subset),
            "accuracy_strict": _pct(c["dung"] + c["tu_choi_dung"], len(subset)),
            "accuracy_lenient": _pct(
                c["dung"] + 0.5 * c["mot_phan"] + c["tu_choi_dung"], len(subset)
            ),
        }

    hallu = compute_hallucination_metrics({"label": r["label"]} for r in graded)["overall"]
    return {
        "n_total": len(rows),
        "n_graded": n,
        "correctness_counts": {k: corr[k] for k in CORRECTNESS_LABELS},
        "accuracy_strict": _pct(corr["dung"] + corr["tu_choi_dung"], n),
        "accuracy_lenient": _pct(corr["dung"] + 0.5 * corr["mot_phan"] + corr["tu_choi_dung"], n),
        "by_answerable": {
            "has_ans": _acc([r for r in graded if r.get("answerable") == "yes"]),
            "no_ans": _acc([r for r in graded if r.get("answerable") == "no"]),
        },
        "hallucination_counts": {k: labels[k] for k in VALID_LABELS},
        "hallucination_rate": hallu["hallucination_rate"],
        "hallucination_rate_all": _pct(labels["sai_bia"] + labels["sai_mau_thuan"], n),
        "unsupported_rate": hallu["unsupported_rate"],
        "citation_counts": {k: cites[k] for k in CITATION_LABELS},
        "citation_acc": _pct(cites["yes"], cites["yes"] + cites["no"]),
    }
