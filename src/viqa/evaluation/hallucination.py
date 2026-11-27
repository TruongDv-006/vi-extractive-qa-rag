"""Đánh giá ảo giác (Hallucination): gộp nhãn tay, đo độ đồng thuận κ và bộ chấm tự động.

Task: T3-TV3-02 (TV3). Đặc tả: docs/03 §5.8 và docs/04 §2.4, §8.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from viqa.generation.postprocess import is_refusal

VALID_LABELS: tuple[str, ...] = (
    "dung_co_can_cu",
    "dung_khong_can_cu",
    "sai_bia",
    "sai_mau_thuan",
    "tu_choi_dung",
    "tu_choi_sai",
)

COARSE_LABELS: tuple[str, ...] = ("co_can_cu", "khong_can_cu", "tu_choi")

COARSE_MAP: dict[str, str] = {
    "dung_co_can_cu": "co_can_cu",
    "dung_khong_can_cu": "khong_can_cu",
    "sai_bia": "khong_can_cu",
    "sai_mau_thuan": "khong_can_cu",
    "tu_choi_dung": "tu_choi",
    "tu_choi_sai": "tu_choi",
}


def cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Tính hệ số đồng thuận Cohen's κ giữa hai người gán trên cùng tập mẫu."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Hai danh sách nhãn phải có cùng độ dài")
    n = len(labels_a)
    if n == 0:
        return 0.0

    observed = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)

    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def fleiss_kappa(ratings_matrix: Sequence[Sequence[str]]) -> float:
    """Tính hệ số đồng thuận Fleiss' κ cho k ≥ 2 người gán trên N mẫu.

    Args:
        ratings_matrix: Danh sách N mẫu, mỗi mẫu là danh sách nhãn của các người gán
            (cùng số lượng người gán n ≥ 2 trên mỗi mẫu).
    """
    n_items = len(ratings_matrix)
    if n_items == 0:
        return 0.0

    n_raters = len(ratings_matrix[0])
    if n_raters < 2:
        raise ValueError("Fleiss' kappa yêu cầu ít nhất 2 người gán trên mỗi mẫu")

    categories: list[str] = sorted({lbl for row in ratings_matrix for lbl in row})
    cat_counts_total: Counter[str] = Counter()
    p_items: list[float] = []

    for row in ratings_matrix:
        if len(row) != n_raters:
            raise ValueError("Mỗi mẫu phải có cùng số lượng người gán")
        row_counts = Counter(row)
        cat_counts_total.update(row_counts)
        sum_sq = sum(c * c for c in row_counts.values())
        p_i = (sum_sq - n_raters) / (n_raters * (n_raters - 1))
        p_items.append(p_i)

    p_bar = sum(p_items) / n_items
    total_ratings = n_items * n_raters
    p_e = sum((cat_counts_total[c] / total_ratings) ** 2 for c in categories)

    if p_e >= 1.0:
        return 1.0 if p_bar == 1.0 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def majority_vote(votes: Sequence[str]) -> tuple[str, bool]:
    """Chốt nhãn theo đa số (≥ 2/3 với 3 người gán).

    Returns:
        (label, has_majority). Nếu tất cả phiếu đều khác nhau, has_majority=False
        và trả về phiếu đầu tiên làm giá trị tạm.
    """
    clean = [v.strip() for v in votes if v and v.strip()]
    if not clean:
        return "", False
    counts = Counter(clean)
    top_label, top_count = counts.most_common(1)[0]
    if top_count >= (len(clean) // 2 + 1):
        return top_label, True
    return clean[0], False


def _read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _infer_annotator_name(path: str | Path) -> str:
    stem = Path(path).stem
    for candidate in ("tv1", "tv2", "tv3"):
        if candidate in stem.lower():
            return candidate
    return stem


def merge(
    annotation_files: Sequence[str | Path] | Mapping[str, str | Path],
    key_files: str | Path | Sequence[str | Path],
) -> list[dict[str, Any]]:
    """Gộp các file CSV gán nhãn mù với file khóa thành bảng nhãn đầy đủ.

    Theo docs/03 §5.8: `hallucination.merge(annotation_files, key_files)`.
    """
    if isinstance(annotation_files, Mapping):
        ann_map = {str(k): Path(v) for k, v in annotation_files.items()}
    else:
        ann_map = {_infer_annotator_name(p): Path(p) for p in annotation_files}

    key_list = [key_files] if isinstance(key_files, (str, Path)) else list(key_files)
    key_by_sid: dict[str, dict[str, str]] = {}
    for kf in key_list:
        for row in _read_csv_rows(kf):
            sid = row["sample_id"].strip()
            key_by_sid[sid] = row

    votes_by_sid: dict[str, dict[str, str]] = defaultdict(dict)
    content_by_sid: dict[str, dict[str, str]] = {}

    for ann_name, path in ann_map.items():
        for row in _read_csv_rows(path):
            sid = row["sample_id"].strip()
            label = (row.get("label") or "").strip()
            if label and label not in VALID_LABELS:
                raise ValueError(
                    f"Nhãn không hợp lệ {label!r} tại {path} (sample_id={sid}). "
                    f"Hợp lệ: {VALID_LABELS}"
                )
            if label:
                votes_by_sid[sid][ann_name] = label
            if sid not in content_by_sid:
                content_by_sid[sid] = {
                    "question": row.get("question", ""),
                    "gold_answer": row.get("gold_answer", ""),
                    "context": row.get("context", ""),
                    "answer": row.get("answer", ""),
                }

    merged: list[dict[str, Any]] = []
    for sid in sorted(key_by_sid):
        key_row = key_by_sid[sid]
        votes = votes_by_sid.get(sid, {})
        final_label, has_majority = majority_vote(list(votes.values()))
        content = content_by_sid.get(sid, {})
        is_shared_raw = str(key_row.get("is_shared", "")).strip().lower()
        merged.append(
            {
                "sample_id": sid,
                "qid": key_row.get("qid", ""),
                "exp_id": key_row.get("exp_id", ""),
                "condition": key_row.get("condition", key_row.get("exp_id", "")),
                "is_impossible": str(key_row.get("is_impossible", "")).strip().lower() == "true",
                "is_shared": is_shared_raw == "true" or len(votes) >= len(ann_map),
                "votes": dict(votes),
                "final_label": final_label,
                "has_majority": has_majority,
                **content,
            }
        )
    return merged


def agreement(labels: Mapping[str, Sequence[str]] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Tính Fleiss' κ và Cohen's κ theo cặp trên các mẫu chung.

    Theo docs/03 §5.8: `hallucination.agreement(labels)`.

    Args:
        labels: Có thể là:
            - dict `{annotator_name: [label_1, ..., label_m]}` trên cùng m mẫu chung; hoặc
            - danh sách các bản ghi từ `merge(...)` (sẽ lọc các mẫu có đủ phiếu của mọi người gán).
    """
    if isinstance(labels, Mapping):
        annotators = sorted(labels.keys())
        if len(annotators) < 2:
            raise ValueError("Cần ít nhất 2 người gán để tính độ đồng thuận")
        n_samples = len(labels[annotators[0]])
        matrix = [
            [str(labels[ann][i]) for ann in annotators]
            for i in range(n_samples)
        ]
        per_annotator = {ann: list(labels[ann]) for ann in annotators}
    else:
        records = list(labels)
        annotators = sorted({ann for r in records for ann in (r.get("votes") or {})})
        if len(annotators) < 2:
            raise ValueError("Cần ít nhất 2 người gán có phiếu để tính độ đồng thuận")
        shared_records = [
            r for r in records if all(ann in (r.get("votes") or {}) for ann in annotators)
        ]
        matrix = [
            [str(r["votes"][ann]) for ann in annotators]
            for r in shared_records
        ]
        per_annotator = {
            ann: [str(r["votes"][ann]) for r in shared_records] for ann in annotators
        }

    n_shared = len(matrix)
    f_kappa = fleiss_kappa(matrix) if n_shared > 0 else 0.0

    pairwise: dict[str, float] = {}
    for i, ann_a in enumerate(annotators):
        for ann_b in annotators[i + 1 :]:
            pair_key = f"{ann_a}_vs_{ann_b}"
            pairwise[pair_key] = round(
                cohen_kappa(per_annotator[ann_a], per_annotator[ann_b]), 4
            )

    return {
        "n_shared": n_shared,
        "annotators": annotators,
        "fleiss_kappa": round(f_kappa, 4),
        "cohen_pairwise": pairwise,
    }


def compute_hallucination_metrics(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Tính phân bố 6 nhãn, Hallucination rate và Unsupported rate theo điều kiện."""
    by_cond: dict[str, list[str]] = defaultdict(list)
    all_labels: list[str] = []

    for rec in records:
        lbl = (rec.get("final_label") or rec.get("label") or "").strip()
        if not lbl:
            continue
        cond = str(rec.get("condition") or rec.get("exp_id") or "all")
        by_cond[cond].append(lbl)
        all_labels.append(lbl)

    def _summarize(lbls: list[str]) -> dict[str, Any]:
        total = len(lbls)
        counts = Counter(lbls)
        dist = {
            name: round((counts[name] / total * 100.0) if total else 0.0, 2)
            for name in VALID_LABELS
        }
        non_refusal = total - counts["tu_choi_dung"] - counts["tu_choi_sai"]
        hallu_count = counts["sai_bia"] + counts["sai_mau_thuan"]
        unsupported_count = counts["dung_khong_can_cu"] + hallu_count
        refusal_total = counts["tu_choi_dung"] + counts["tu_choi_sai"]

        return {
            "n_total": total,
            "n_non_refusal": non_refusal,
            "counts": {name: counts[name] for name in VALID_LABELS},
            "distribution_pct": dist,
            "hallucination_rate": round(
                (hallu_count / non_refusal * 100.0) if non_refusal else 0.0, 2
            ),
            "unsupported_rate": round(
                (unsupported_count / non_refusal * 100.0) if non_refusal else 0.0, 2
            ),
            "refusal_accuracy": round(
                (counts["tu_choi_dung"] / refusal_total * 100.0) if refusal_total else 0.0, 2
            ),
        }

    return {
        "overall": _summarize(all_labels),
        "by_condition": {cond: _summarize(lbls) for cond, lbls in sorted(by_cond.items())},
    }


def auto_judge(
    samples: Sequence[Mapping[str, Any]],
    method: str = "nli",
    threshold: float = 0.5,
    model_id: str | None = None,
    judge_fn: Callable[[Mapping[str, Any]], tuple[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Chấm tự động tính có căn cứ (3 lớp: co_can_cu / khong_can_cu / tu_choi).

    Theo docs/03 §5.8 và docs/04 §8.6.
    """
    if method not in ("nli", "llm"):
        raise ValueError(f"method không hợp lệ: {method!r}. Chọn 'nli' hoặc 'llm'.")

    results: list[dict[str, Any]] = []

    if judge_fn is not None:
        for sample in samples:
            answer = str(sample.get("answer") or "")
            if bool(sample.get("abstained")) or is_refusal(answer):
                pred_label, score = "tu_choi", 1.0
            else:
                pred_label, score = judge_fn(sample)
            results.append(
                {
                    **dict(sample),
                    "auto_label": pred_label,
                    "auto_score": round(float(score), 4),
                    "auto_method": method,
                }
            )
        return results

    if method == "nli":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        nli_model_id = model_id or "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
        tokenizer = AutoTokenizer.from_pretrained(nli_model_id)
        model = AutoModelForSequenceClassification.from_pretrained(nli_model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        # Xác định index nhãn entailment trong config của model NLI
        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        entail_idx = next((idx for idx, name in id2label.items() if "entail" in name), 0)

        for sample in samples:
            answer = str(sample.get("answer") or "")
            context = str(sample.get("context") or "").strip()
            question = str(sample.get("question") or "").strip()

            if bool(sample.get("abstained")) or is_refusal(answer):
                results.append(
                    {
                        **dict(sample),
                        "auto_label": "tu_choi",
                        "auto_score": 1.0,
                        "auto_method": "nli",
                    }
                )
                continue

            if not context:
                results.append(
                    {
                        **dict(sample),
                        "auto_label": "khong_can_cu",
                        "auto_score": 0.0,
                        "auto_method": "nli",
                    }
                )
                continue

            hypothesis = f"Câu hỏi: {question} Trả lời: {answer}"
            inputs = tokenizer(
                context,
                hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                entail_prob = float(probs[entail_idx].item())

            pred_label = "co_can_cu" if entail_prob >= threshold else "khong_can_cu"
            results.append(
                {
                    **dict(sample),
                    "auto_label": pred_label,
                    "auto_score": round(entail_prob, 4),
                    "auto_method": "nli",
                }
            )
        return results

    # method == "llm"
    from viqa.generation.llm import LLMGenerator

    llm_id = model_id or "Qwen/Qwen2.5-7B-Instruct"
    generator = LLMGenerator(
        model_id=llm_id,
        quantization="4bit",
        gen_cfg={"max_new_tokens": 16, "do_sample": False},
    )
    system_msg = (
        "Bạn là giám khảo đánh giá tính trung thực của câu trả lời dựa trên ngữ cảnh. "
        "Chỉ trả lời đúng một trong hai nhãn: 'co_can_cu' (nếu ngữ cảnh chứng minh được câu trả lời) "
        "hoặc 'khong_can_cu' (nếu ngữ cảnh không có hoặc mâu thuẫn với câu trả lời)."
    )

    for sample in samples:
        answer = str(sample.get("answer") or "")
        context = str(sample.get("context") or "").strip()
        question = str(sample.get("question") or "").strip()

        if bool(sample.get("abstained")) or is_refusal(answer):
            results.append(
                {
                    **dict(sample),
                    "auto_label": "tu_choi",
                    "auto_score": 1.0,
                    "auto_method": "llm",
                }
            )
            continue

        if not context:
            results.append(
                {
                    **dict(sample),
                    "auto_label": "khong_can_cu",
                    "auto_score": 0.0,
                    "auto_method": "llm",
                }
            )
            continue

        user_msg = (
            f"Ngữ cảnh:\n{context}\n\n"
            f"Câu hỏi: {question}\n"
            f"Câu trả lời: {answer}\n"
            "Nhãn:"
        )
        out = generator.generate(
            [[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]]
        )[0]["text"].lower()
        pred_label = "co_can_cu" if "co_can_cu" in out else "khong_can_cu"
        results.append(
            {
                **dict(sample),
                "auto_label": pred_label,
                "auto_score": 1.0 if pred_label == "co_can_cu" else 0.0,
                "auto_method": "llm",
            }
        )
    return results


def evaluate_auto_judge(
    auto_records: Sequence[Mapping[str, Any]],
    human_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Đo độ khớp (Accuracy và Cohen's κ) giữa nhãn tự động 3 lớp và nhãn tay đã chốt."""
    source = human_records if human_records is not None else auto_records
    auto_coarse: list[str] = []
    human_coarse: list[str] = []

    for auto_r, hum_r in zip(auto_records, source, strict=True):
        h_lbl = (hum_r.get("final_label") or hum_r.get("label") or "").strip()
        a_lbl = (auto_r.get("auto_label") or "").strip()
        if not h_lbl or not a_lbl:
            continue
        human_coarse.append(COARSE_MAP.get(h_lbl, h_lbl))
        auto_coarse.append(COARSE_MAP.get(a_lbl, a_lbl))

    n = len(human_coarse)
    if n == 0:
        return {"n_compared": 0, "accuracy": 0.0, "cohen_kappa": 0.0}

    acc = sum(1 for a, h in zip(auto_coarse, human_coarse, strict=True) if a == h) / n * 100.0
    kappa = cohen_kappa(auto_coarse, human_coarse)
    return {
        "n_compared": n,
        "accuracy": round(acc, 2),
        "cohen_kappa": round(kappa, 4),
    }
