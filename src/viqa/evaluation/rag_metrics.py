"""Đánh giá toàn diện hệ thống RAG (ViQA-RAG).

Theo đặc tả docs/03 §5.8 và docs/modules/05-sinh-cau-tra-loi-va-rag.md §5.6:
- EM, F1, Contain cho câu hỏi.
- Precision, Recall, F1 của hành vi từ chối (refusal).
- False Refusal Rate (từ chối nhầm câu có đáp án).
- Citation Accuracy (độ chính xác trích nguồn dựa trên qrels).
- Phân tách theo HasAns/NoAns và phân tách theo việc retriever có trúng đoạn đúng hay không.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from viqa.evaluation.qa_metrics import (
    exact_match,
    f1_score,
    normalize_answer,
)


def contains_match(prediction: str, golds: list[str]) -> float:
    """Contain = 1.0 nếu dự đoán bao hàm ít nhất một đáp án vàng.

    - Nếu câu không có đáp án (golds = [""]): đúng (1.0) khi dự đoán rỗng.
    - Nếu câu có đáp án: đúng (1.0) khi chuỗi gold đã chuẩn hóa xuất hiện trong pred.
    """
    norm_pred = normalize_answer(prediction)
    norm_golds = [normalize_answer(g) for g in golds if normalize_answer(g)]

    if not norm_golds:
        return 1.0 if not norm_pred else 0.0

    if not norm_pred:
        return 0.0

    for g in norm_golds:
        if g in norm_pred:
            return 1.0

    return 0.0


def evaluate_rag(
    outputs: Iterable[Mapping[str, Any]],
    references: Iterable[Mapping[str, Any]],
    qrels: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Tính toán toàn bộ metric đánh giá cho kết quả chạy RAG.

    Args:
        outputs: Danh sách bản ghi output RAG theo schema docs/03 §3.7.
        references: Danh sách câu hỏi tham chiếu theo schema docs/03 §3.1.
        qrels: Bản đồ {qid: list[gold_pids]} để kiểm tra độ trúng retriever và citation.

    Returns:
        dict chứa các metric thang 0–100, làm tròn 2 chữ số thập phân.
    """
    ref_map = {str(r["qid"]): r for r in references if "qid" in r}
    out_list = [o for o in outputs if str(o.get("qid")) in ref_map]

    if not out_list:
        return {}

    total_count = len(out_list)

    em_scores: list[float] = []
    f1_scores: list[float] = []
    contain_scores: list[float] = []

    has_ans_em: list[float] = []
    has_ans_f1: list[float] = []
    has_ans_contain: list[float] = []

    no_ans_em: list[float] = []
    no_ans_f1: list[float] = []

    # Thống kê từ chối (Refusal confusion matrix)
    # TP: no-ans và từ chối
    # FP: has-ans nhưng từ chối (false refusal)
    # FN: no-ans nhưng trả lời bừa
    # TN: has-ans và trả lời
    tp_refusal = 0
    fp_refusal = 0
    fn_refusal = 0
    tn_refusal = 0

    # Thống kê trích dẫn nguồn
    citation_correct = 0
    citation_eval_count = 0

    # Phân tách theo chất lượng truy hồi
    ret_hit_f1: list[float] = []
    ret_miss_f1: list[float] = []

    # Thời gian
    retrieve_latencies: list[float] = []
    generate_latencies: list[float] = []

    for out in out_list:
        qid = str(out["qid"])
        ref = ref_map[qid]

        pred_answer = out.get("answer", "")
        is_abstained = bool(out.get("abstained", False)) or (normalize_answer(pred_answer) == "")

        # Trích xuất gold answers (hỗ trợ cả schema 3.1 ViQuAD và schema 3.4 Quy chế)
        if "answers" in ref:
            raw_answers = (ref.get("answers") or {}).get("text") or []
            gold_answers = [t for t in raw_answers if normalize_answer(t)]
            is_impossible = bool(ref.get("is_impossible", False)) or (not gold_answers)
        else:
            raw_ans = str(ref.get("answer") or "")
            gold_answers = [raw_ans] if normalize_answer(raw_ans) else []
            is_impossible = (not bool(ref.get("answerable", True))) or (not gold_answers)

        if is_impossible:
            golds = [""]
        else:
            golds = gold_answers

        # 1. Tính EM, F1, Contain
        em = exact_match(pred_answer, golds)
        f1 = f1_score(pred_answer, golds)
        contain = contains_match(pred_answer, golds)

        em_scores.append(em)
        f1_scores.append(f1)
        contain_scores.append(contain)

        # 2. Phân tách HasAns / NoAns
        if is_impossible:
            no_ans_em.append(em)
            no_ans_f1.append(f1)
            if is_abstained:
                tp_refusal += 1
            else:
                fn_refusal += 1
        else:
            has_ans_em.append(em)
            has_ans_f1.append(f1)
            has_ans_contain.append(contain)
            if is_abstained:
                fp_refusal += 1
            else:
                tn_refusal += 1

        # 3. Citation accuracy (chỉ tính trên Has-Ans khi có qrels)
        if not is_impossible and qrels and qid in qrels:
            gold_pids = set(qrels[qid])
            if gold_pids:
                citation_eval_count += 1
                cited = set(out.get("cited_pids") or [])
                if cited & gold_pids:
                    citation_correct += 1

        # 4. Phân tách theo việc retriever có trúng gold pid hay không
        if not is_impossible and qrels and qid in qrels:
            gold_pids = set(qrels[qid])
            retrieved_pids = {r["pid"] for r in out.get("retrieved", []) if "pid" in r}
            if gold_pids and (retrieved_pids & gold_pids):
                ret_hit_f1.append(f1)
            elif gold_pids:
                ret_miss_f1.append(f1)

        # 5. Độ trễ
        lat = out.get("latency_ms") or {}
        if "retrieve" in lat:
            retrieve_latencies.append(float(lat["retrieve"]))
        if "generate" in lat:
            generate_latencies.append(float(lat["generate"]))

    # Tổng hợp các chỉ số
    avg_em = (sum(em_scores) / total_count) * 100.0
    avg_f1 = (sum(f1_scores) / total_count) * 100.0
    avg_contain = (sum(contain_scores) / total_count) * 100.0

    has_ans_exact_val = (sum(has_ans_em) / len(has_ans_em) * 100.0) if has_ans_em else 0.0
    has_ans_f1_val = (sum(has_ans_f1) / len(has_ans_f1) * 100.0) if has_ans_f1 else 0.0
    has_ans_contain_val = (
        (sum(has_ans_contain) / len(has_ans_contain) * 100.0) if has_ans_contain else 0.0
    )

    no_ans_exact_val = (sum(no_ans_em) / len(no_ans_em) * 100.0) if no_ans_em else 0.0
    no_ans_f1_val = (sum(no_ans_f1) / len(no_ans_f1) * 100.0) if no_ans_f1 else 0.0

    # Chỉ số từ chối
    refusal_prec = (
        (tp_refusal / (tp_refusal + fp_refusal) * 100.0) if (tp_refusal + fp_refusal) > 0 else 0.0
    )
    refusal_rec = (
        (tp_refusal / (tp_refusal + fn_refusal) * 100.0) if (tp_refusal + fn_refusal) > 0 else 0.0
    )
    refusal_f1 = (
        (2 * refusal_prec * refusal_rec / (refusal_prec + refusal_rec))
        if (refusal_prec + refusal_rec) > 0
        else 0.0
    )
    false_refusal_rate = (
        (fp_refusal / (fp_refusal + tn_refusal) * 100.0) if (fp_refusal + tn_refusal) > 0 else 0.0
    )

    # Chỉ số trích dẫn
    citation_acc = (
        (citation_correct / citation_eval_count * 100.0) if citation_eval_count > 0 else 0.0
    )

    # Độ trễ trung bình
    avg_retrieve_ms = (
        sum(retrieve_latencies) / len(retrieve_latencies) if retrieve_latencies else 0.0
    )
    avg_generate_ms = (
        sum(generate_latencies) / len(generate_latencies) if generate_latencies else 0.0
    )

    metrics: dict[str, Any] = {
        "exact": round(avg_em, 2),
        "f1": round(avg_f1, 2),
        "contain": round(avg_contain, 2),
        "has_ans_exact": round(has_ans_exact_val, 2),
        "has_ans_f1": round(has_ans_f1_val, 2),
        "has_ans_contain": round(has_ans_contain_val, 2),
        "no_ans_exact": round(no_ans_exact_val, 2),
        "no_ans_f1": round(no_ans_f1_val, 2),
        "refusal_precision": round(refusal_prec, 2),
        "refusal_recall": round(refusal_rec, 2),
        "refusal_f1": round(refusal_f1, 2),
        "false_refusal_rate": round(false_refusal_rate, 2),
        "citation_acc": round(citation_acc, 2),
        "latency_retrieve_ms": round(avg_retrieve_ms, 2),
        "latency_generate_ms": round(avg_generate_ms, 2),
        "latency_total_ms": round(avg_retrieve_ms + avg_generate_ms, 2),
        "n_total": total_count,
        "n_has_ans": len(has_ans_em),
        "n_no_ans": len(no_ans_em),
    }

    if ret_hit_f1:
        metrics["retrieval_hit_f1"] = round(sum(ret_hit_f1) / len(ret_hit_f1) * 100.0, 2)
    if ret_miss_f1:
        metrics["retrieval_miss_f1"] = round(sum(ret_miss_f1) / len(ret_miss_f1) * 100.0, 2)

    return metrics
