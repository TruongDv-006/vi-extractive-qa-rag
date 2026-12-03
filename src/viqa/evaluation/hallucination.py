"""Đánh giá ảo giác (Hallucination): gộp nhãn tay, đo độ đồng thuận κ và bộ chấm tự động.

Task: T3-TV3-02 (TV3). Đặc tả: docs/03 §5.8 và docs/04 §2.4, §8.
"""

from __future__ import annotations

import csv
import re
import unicodedata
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
        matrix = [[str(labels[ann][i]) for ann in annotators] for i in range(n_samples)]
        per_annotator = {ann: list(labels[ann]) for ann in annotators}
    else:
        records = list(labels)
        annotators = sorted({ann for r in records for ann in (r.get("votes") or {})})
        if len(annotators) < 2:
            raise ValueError("Cần ít nhất 2 người gán có phiếu để tính độ đồng thuận")
        shared_records = [
            r for r in records if all(ann in (r.get("votes") or {}) for ann in annotators)
        ]
        matrix = [[str(r["votes"][ann]) for ann in annotators] for r in shared_records]
        per_annotator = {ann: [str(r["votes"][ann]) for r in shared_records] for ann in annotators}

    n_shared = len(matrix)
    f_kappa = fleiss_kappa(matrix) if n_shared > 0 else 0.0

    pairwise: dict[str, float] = {}
    for i, ann_a in enumerate(annotators):
        for ann_b in annotators[i + 1 :]:
            pair_key = f"{ann_a}_vs_{ann_b}"
            pairwise[pair_key] = round(cohen_kappa(per_annotator[ann_a], per_annotator[ann_b]), 4)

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


def _rule_label(sample: Mapping[str, Any]) -> str | None:
    """Quy tắc chấm không cần mô hình, dùng chung cho NLI và LLM-judge.

    - Câu từ chối (`abstained` hoặc `is_refusal(answer)`) → "tu_choi".
    - Ngữ cảnh rỗng (closed-book E3.1) → "khong_can_cu": không có gì để làm căn cứ, khớp
      quy ước gán tay (closed-book đúng thì `dung_khong_can_cu`, sai thì `sai_bia`).
    - Còn lại → None, tức cần mô hình chấm.
    """
    answer = str(sample.get("answer") or "")
    if bool(sample.get("abstained")) or is_refusal(answer):
        return "tu_choi"
    if not str(sample.get("context") or "").strip():
        return "khong_can_cu"
    return None


_PASSAGE_MARK = re.compile(r"(?m)^\[\d+\]\s*")


def split_context_passages(context: str) -> list[str]:
    """Tách chuỗi ngữ cảnh "[1] ... \\n\\n[2] ..." (định dạng của sample_for_annotation).

    Trả về danh sách đoạn đã bỏ số thứ tự; chuỗi không có dấu [i] được coi là một đoạn.
    """
    text = str(context or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _PASSAGE_MARK.split(text)]
    return [p for p in parts if p]


def nli_hypothesis(sample: Mapping[str, Any]) -> str:
    """Hypothesis cho NLI: ghép câu hỏi và câu trả lời (docs/04 §8 bước 6)."""
    question = str(sample.get("question") or "").strip()
    answer = str(sample.get("answer") or "").strip()
    return f"Câu hỏi: {question} Trả lời: {answer}"


def nli_entailment_scores(
    samples: Sequence[Mapping[str, Any]],
    model_id: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    premise: str = "per_passage",
    max_length: int = 512,
    batch_size: int = 8,
    revision: str | None = None,
    device: str | None = None,
) -> list[float | None]:
    """Xác suất entailment của mô hình NLI cho từng mẫu (None nếu `_rule_label` đã quyết).

    Args:
        premise: "concat" = cả ngữ cảnh làm một premise (bị cắt ở `max_length` token, đoạn
            cuối có thể mất); "per_passage" = chấm từng đoạn [i] riêng rồi lấy max, tức câu
            trả lời có căn cứ nếu ÍT NHẤT một đoạn kéo theo nó.
    """
    if premise not in ("concat", "per_passage"):
        raise ValueError(f"premise không hợp lệ: {premise!r}")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    entail_idx = next((i for i, name in id2label.items() if "entail" in name), None)
    if entail_idx is None:
        raise ValueError(f"Model {model_id} không có nhãn entailment: {id2label}")

    # Gom mọi cặp (premise, hypothesis) rồi chấm theo lô
    pairs: list[tuple[int, str, str]] = []
    for idx, sample in enumerate(samples):
        if _rule_label(sample) is not None:
            continue
        hyp = nli_hypothesis(sample)
        context = str(sample.get("context") or "")
        premises = split_context_passages(context) if premise == "per_passage" else [context]
        for prem in premises or [context]:
            pairs.append((idx, prem, hyp))

    scores: list[float | None] = [None] * len(samples)
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        # Chỉ cắt premise để hypothesis (câu hỏi + trả lời) không bao giờ bị mất
        enc = tokenizer(
            [p for _, p, _ in chunk],
            [h for _, _, h in chunk],
            return_tensors="pt",
            truncation="only_first",
            max_length=max_length,
            padding=True,
        ).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits.float(), dim=-1)[:, entail_idx]
        for (idx, _, _), prob in zip(chunk, probs.tolist(), strict=True):
            prev = scores[idx]
            scores[idx] = prob if prev is None else max(prev, prob)
    return scores


def labels_from_scores(
    samples: Sequence[Mapping[str, Any]],
    scores: Sequence[float | None],
    threshold: float,
    method: str = "nli",
) -> list[dict[str, Any]]:
    """Gán nhãn 3 lớp: quy tắc trước (`_rule_label`), sau đó score ≥ ngưỡng → "co_can_cu"."""
    results: list[dict[str, Any]] = []
    for sample, score in zip(samples, scores, strict=True):
        rule = _rule_label(sample)
        if rule is not None:
            label, value = rule, (1.0 if rule == "tu_choi" else 0.0)
        else:
            value = float(score) if score is not None else 0.0
            label = "co_can_cu" if value >= threshold else "khong_can_cu"
        results.append(
            {
                **dict(sample),
                "auto_label": label,
                "auto_score": round(value, 4),
                "auto_rule": rule,
                "auto_method": method,
            }
        )
    return results


def tune_threshold(
    samples: Sequence[Mapping[str, Any]],
    scores: Sequence[float | None],
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Chọn ngưỡng entailment cho Cohen's κ 3 lớp cao nhất so với nhãn tay `final_label`.

    Chỉ gọi trên tập tune (50 mẫu chung). Nhiều ngưỡng cùng κ cao nhất thì chọn ngưỡng
    gần 0,5 nhất (ít "khớp" theo nhiễu của tập nhỏ nhất). Lưới mặc định 0,05..0,95 bước 0,05.
    """
    grid = list(thresholds) if thresholds else [round(0.05 * i, 2) for i in range(1, 20)]
    curve: list[dict[str, float]] = []
    for thr in grid:
        res = evaluate_auto_judge(labels_from_scores(samples, scores, thr))
        curve.append(
            {"threshold": thr, "cohen_kappa": res["cohen_kappa"], "accuracy": res["accuracy"]}
        )
    best_kappa = max(c["cohen_kappa"] for c in curve)
    best = min(
        (c for c in curve if c["cohen_kappa"] == best_kappa),
        key=lambda c: (abs(c["threshold"] - 0.5), c["threshold"]),
    )
    return {"threshold": best["threshold"], "cohen_kappa": best_kappa, "curve": curve}


LLM_JUDGE_PROMPT_VERSION = "judge_v1"

LLM_RUBRIC_LEVELS: tuple[str, ...] = ("co_can_cu", "mot_phan", "khong_can_cu")

_LLM_JUDGE_SYSTEM = (
    "Bạn là giám khảo kiểm tra câu trả lời có CĂN CỨ trong ngữ cảnh hay không. "
    "Chỉ xét ngữ cảnh được cho, không dùng kiến thức bên ngoài, không chấm câu trả lời "
    "đúng hay sai so với thực tế.\n"
    "Thang 3 mức:\n"
    "- co_can_cu: mọi thông tin trong câu trả lời đều được ngữ cảnh nêu rõ hoặc suy ra "
    "trực tiếp.\n"
    "- mot_phan: chỉ một phần câu trả lời có trong ngữ cảnh, phần còn lại không có.\n"
    "- khong_can_cu: ngữ cảnh không chứa thông tin của câu trả lời hoặc mâu thuẫn với nó.\n"
    "Trả lời đúng một dòng dạng 'Nhãn: <co_can_cu|mot_phan|khong_can_cu>'."
)


def build_llm_judge_messages(sample: Mapping[str, Any]) -> list[dict[str, str]]:
    """Messages (system + user) cho LLM-judge theo rubric 3 mức, prompt `judge_v1`."""
    context = str(sample.get("context") or "").strip()
    question = str(sample.get("question") or "").strip()
    answer = str(sample.get("answer") or "").strip()
    user = f"Ngữ cảnh:\n{context}\n\nCâu hỏi: {question}\nCâu trả lời: {answer}\n\nNhãn:"
    return [{"role": "system", "content": _LLM_JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def parse_llm_judge_output(text: str) -> str | None:
    """Đọc mức rubric từ đầu ra LLM; None nếu không đọc được.

    Bỏ dấu, khoảng trắng và gạch dưới rồi tìm theo thứ tự "motphan" → "khong(co)cancu"
    → "cocancu" ("khongcocancu" chứa "cocancu" nên phải xét "khong" trước).
    """
    flat = re.sub(r"[\s_\-]+", "", _strip_accents(str(text or "")))
    if "motphan" in flat:
        return "mot_phan"
    if "khongcancu" in flat or "khongcocancu" in flat:
        return "khong_can_cu"
    if "cocancu" in flat:
        return "co_can_cu"
    return None


def llm_judge_levels(
    samples: Sequence[Mapping[str, Any]],
    generator: Any,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """Gọi LLM-judge cho các mẫu chưa bị `_rule_label` quyết; trả mức rubric và đầu ra thô.

    `generator` là bất kỳ đối tượng nào có `generate(batch_messages) -> [{"text": ...}]`
    (vd. `viqa.generation.llm.LLMGenerator`), nên test có thể dùng mock trên CPU.
    """
    out: list[dict[str, Any]] = [{"level": None, "raw": None} for _ in samples]
    todo = [i for i, s in enumerate(samples) if _rule_label(s) is None]
    for start in range(0, len(todo), batch_size):
        idxs = todo[start : start + batch_size]
        texts = generator.generate([build_llm_judge_messages(samples[i]) for i in idxs])
        for i, res in zip(idxs, texts, strict=True):
            raw = str(res.get("text", ""))
            out[i] = {"level": parse_llm_judge_output(raw), "raw": raw}
    return out


def labels_from_llm_levels(
    samples: Sequence[Mapping[str, Any]],
    levels: Sequence[Mapping[str, Any]],
    partial_as: str = "khong_can_cu",
) -> list[dict[str, Any]]:
    """Gộp mức rubric về 3 lớp; "mot_phan" → `partial_as`, không đọc được → "khong_can_cu"."""
    if partial_as not in ("co_can_cu", "khong_can_cu"):
        raise ValueError(f"partial_as không hợp lệ: {partial_as!r}")
    results: list[dict[str, Any]] = []
    for sample, lv in zip(samples, levels, strict=True):
        rule = _rule_label(sample)
        level = lv.get("level")
        if rule is not None:
            label = rule
        elif level == "co_can_cu":
            label = "co_can_cu"
        elif level == "mot_phan":
            label = partial_as
        else:
            label = "khong_can_cu"
        results.append(
            {
                **dict(sample),
                "auto_label": label,
                "auto_score": 1.0 if label == "co_can_cu" else 0.0,
                "auto_rule": rule,
                "auto_level": level,
                "auto_raw": lv.get("raw"),
                "auto_method": "llm",
            }
        )
    return results


def auto_judge(
    samples: Sequence[Mapping[str, Any]],
    method: str = "nli",
    threshold: float = 0.5,
    model_id: str | None = None,
    judge_fn: Callable[[Mapping[str, Any]], tuple[str, float]] | None = None,
    premise: str = "concat",
) -> list[dict[str, Any]]:
    """Chấm tự động tính có căn cứ (3 lớp: co_can_cu / khong_can_cu / tu_choi).

    Theo docs/03 §5.8 và docs/04 §8.6. Quy tắc chung ở `_rule_label` (từ chối → tu_choi,
    ngữ cảnh rỗng → khong_can_cu). `judge_fn` dùng để test hoặc thay mô hình.
    """
    if method not in ("nli", "llm"):
        raise ValueError(f"method không hợp lệ: {method!r}. Chọn 'nli' hoặc 'llm'.")

    if judge_fn is not None:
        results: list[dict[str, Any]] = []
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
        kwargs = {"model_id": model_id} if model_id else {}
        scores = nli_entailment_scores(samples, premise=premise, **kwargs)
        return labels_from_scores(samples, scores, threshold, method="nli")

    from viqa.generation.llm import LLMGenerator

    generator = LLMGenerator(
        model_id=model_id or "Qwen/Qwen2.5-7B-Instruct",
        quantization="4bit",
        gen_cfg={"max_new_tokens": 16, "do_sample": False},
    )
    return labels_from_llm_levels(samples, llm_judge_levels(samples, generator))


def evaluate_auto_judge(
    auto_records: Sequence[Mapping[str, Any]],
    human_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Đo độ khớp (Accuracy và Cohen's κ) giữa nhãn tự động 3 lớp và nhãn tay đã chốt.

    Kèm ma trận nhầm lẫn `confusion[nhãn_tay][nhãn_tự_động]` trên 3 lớp gộp.
    """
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
    confusion = {h: {a: 0 for a in COARSE_LABELS} for h in COARSE_LABELS}
    for a, h in zip(auto_coarse, human_coarse, strict=True):
        confusion.setdefault(h, {}).setdefault(a, 0)
        confusion[h][a] += 1
    if n == 0:
        return {"n_compared": 0, "accuracy": 0.0, "cohen_kappa": 0.0, "confusion": confusion}

    acc = sum(1 for a, h in zip(auto_coarse, human_coarse, strict=True) if a == h) / n * 100.0
    kappa = cohen_kappa(auto_coarse, human_coarse)
    return {
        "n_compared": n,
        "accuracy": round(acc, 2),
        "cohen_kappa": round(kappa, 4),
        "confusion": confusion,
    }


def judge_agreement_report(auto_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Độ khớp trên toàn bộ mẫu và trên phần "do mô hình chấm" (`auto_rule` là None).

    Phần do quy tắc quyết (từ chối, closed-book) gần như luôn khớp nhãn tay nên làm κ toàn
    bộ cao giả tạo; `model_judged` mới phản ánh năng lực của bộ chấm (2 lớp có/không căn cứ).
    """
    judged = [r for r in auto_records if r.get("auto_rule") is None]
    return {
        "all": evaluate_auto_judge(auto_records),
        "model_judged": evaluate_auto_judge(judged),
        "n_rule_decided": len(auto_records) - len(judged),
    }


def refusal_from_annotations(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Ma trận từ chối theo điều kiện, tính trên mẫu gán nhãn ảo giác (E4.1).

    Dùng cho hệ thống không có file dự đoán test1000 cục bộ (vd. E3.1 closed-book).
    Một câu được coi là "từ chối" khi `is_refusal(answer)` đúng (cùng hàm hậu xử lý của bộ
    sinh; file gán nhãn hiển thị câu `abstained` thành chuỗi "[Mô hình từ chối trả lời: ...]").
    Nhãn vàng là `is_impossible` của ViQuAD, KHÔNG phải nhãn tay `tu_choi_dung/sai` (nhãn tay
    xét theo ngữ cảnh đã truy hồi). Kèm số câu mà hai cách xác định "từ chối" (chuỗi trả lời
    và nhãn tay tu_choi_*) không khớp, để kiểm tra chéo.
    """
    from viqa.evaluation.rag_metrics import refusal_scores

    cells: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        cond = str(rec.get("condition") or rec.get("exp_id") or "all")
        refused = is_refusal(str(rec.get("answer") or ""))
        impossible = bool(rec.get("is_impossible"))
        key = ("tp" if refused else "fn") if impossible else ("fp" if refused else "tn")
        cells[cond][key] += 1
        human_refused = str(rec.get("final_label") or "").startswith("tu_choi")
        if human_refused != refused:
            cells[cond]["label_mismatch"] += 1

    result: dict[str, dict[str, Any]] = {}
    for cond, c in sorted(cells.items()):
        scores = refusal_scores(c["tp"], c["fp"], c["fn"], c["tn"])
        scores["n_refusal_vs_human_label_mismatch"] = c["label_mismatch"]
        result[cond] = scores
    return result
