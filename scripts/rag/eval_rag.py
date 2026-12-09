"""Đánh giá kết quả chạy RAG và xuất báo cáo JSON.

Theo đặc tả docs/modules/05-sinh-cau-tra-loi-va-rag.md §5.6 và docs/03 §3.10:
- Đọc file dự đoán outputs/rag/<exp_id>/<split>.jsonl.
- So khớp với references và qrels để tính: EM, F1, Contain, Refusal metrics, Citation accuracy,
Latency.
- In 5 ví dụ tốt và 5 ví dụ lỗi tiêu biểu.
- Xuất file kết quả chuẩn vào results/rag/<exp_id>.json.
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path
from typing import Any

# Đảm bảo import được module viqa từ src
_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.config import load_config  # noqa: E402 (bootstrap sys.path cho CLI)
from viqa.common.io import read_jsonl, write_json  # noqa: E402 (bootstrap sys.path cho CLI)
from viqa.evaluation.qa_metrics import f1_score, normalize_answer  # noqa: E402 (bootstrap sys.path cho CLI)
from viqa.evaluation.rag_metrics import evaluate_rag  # noqa: E402 (bootstrap sys.path cho CLI)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá kết quả RAG pipeline.")
    parser.add_argument(
        "--config", type=str, required=True, help="Đường dẫn file cấu hình YAML của thí nghiệm."
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", help="Ghi đè cấu hình, dạng key=value."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = _ROOT_DIR / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {config_path}")

    cfg = load_config(config_path, overrides=args.overrides)

    exp_id = cfg.get("exp_id", "E3_custom")
    eval_cfg = cfg.get("eval", {})
    split_name = eval_cfg.get("split", "test")

    # 1. Nạp file dự đoán output
    out_dir_str = cfg.get("output_dir", f"outputs/rag/{exp_id}")
    out_dir = Path(out_dir_str)
    if not out_dir.is_absolute():
        out_dir = _ROOT_DIR / out_dir

    pred_file = out_dir / f"{split_name}.jsonl"
    if not pred_file.exists():
        raise FileNotFoundError(f"Chưa có file kết quả dự đoán tại: {pred_file}")

    outputs = read_jsonl(pred_file)
    print(f"[eval_rag] Đã nạp {len(outputs)} dự đoán từ {pred_file}")

    # 2. Nạp file tham chiếu references
    ref_file_str = eval_cfg.get("references", f"data/processed/viquad/{split_name}.jsonl")
    ref_file = Path(ref_file_str)
    if not ref_file.is_absolute():
        ref_file = _ROOT_DIR / ref_file

    if not ref_file.exists():
        raise FileNotFoundError(f"Không tìm thấy file tham chiếu tại: {ref_file}")

    references = read_jsonl(ref_file)

    # 3. Nạp file qrels (nếu có)
    qrels_map: dict[str, list[str]] = {}
    qrels_file_str = eval_cfg.get("qrels")
    if qrels_file_str:
        qrels_file = Path(qrels_file_str)
        if not qrels_file.is_absolute():
            qrels_file = _ROOT_DIR / qrels_file
        if qrels_file.exists():
            for r in read_jsonl(qrels_file):
                if "qid" in r:
                    qrels_map[r["qid"]] = r.get("pids") or r.get("gold_pids") or []

    # 4. Tính toán toàn bộ các chỉ số
    print("[eval_rag] Đang tính toán các metric đánh giá...")
    metrics = evaluate_rag(outputs, references, qrels=qrels_map)

    # 5. In kết quả tổng hợp ra màn hình
    print("\n" + "=" * 60)
    print(f"KẾT QUẢ ĐÁNH GIÁ THÍ NGHIỆM: {exp_id}")
    print(f"Mô tả: {cfg.get('description', '')}")
    print("=" * 60)
    print(
        f"Tổng số câu hỏi:        {metrics.get('n_total', 0)} (HasAns: {metrics.get('n_has_ans', 0)}, NoAns: {metrics.get('n_no_ans', 0)})"  # noqa: E501 (giu nguyen chuoi prompt/log)
    )
    print(f"Exact Match (EM):       {metrics.get('exact', 0.0):.2f}%")
    print(f"F1-Score:               {metrics.get('f1', 0.0):.2f}%")
    print(f"Containment (Bao hàm):  {metrics.get('contain', 0.0):.2f}%")
    print("-" * 60)
    print(f"Has-Ans F1:             {metrics.get('has_ans_f1', 0.0):.2f}%")
    print(f"Has-Ans EM:             {metrics.get('has_ans_exact', 0.0):.2f}%")
    print(f"No-Ans EM:              {metrics.get('no_ans_exact', 0.0):.2f}%")
    print("-" * 60)
    print(f"Refusal Precision:      {metrics.get('refusal_precision', 0.0):.2f}%")
    print(f"Refusal Recall:         {metrics.get('refusal_recall', 0.0):.2f}%")
    print(f"Refusal F1:             {metrics.get('refusal_f1', 0.0):.2f}%")
    print(f"False Refusal Rate:     {metrics.get('false_refusal_rate', 0.0):.2f}%")
    print(f"Citation Accuracy:      {metrics.get('citation_acc', 0.0):.2f}%")
    print("-" * 60)
    print(f"Latency Retrieve:       {metrics.get('latency_retrieve_ms', 0.0):.2f} ms")
    print(f"Latency Generate:       {metrics.get('latency_generate_ms', 0.0):.2f} ms")
    print(f"Latency Total:          {metrics.get('latency_total_ms', 0.0):.2f} ms")
    print("=" * 60)

    # 6. Trích xuất 5 ví dụ tốt và 5 ví dụ xấu
    ref_map = {r["qid"]: r for r in references}
    scored_examples: list[dict[str, Any]] = []

    for out in outputs:
        qid = out.get("qid")
        if qid not in ref_map:
            continue
        ref = ref_map[qid]
        if "answers" in ref:
            raw_answers = (ref.get("answers") or {}).get("text") or []
            golds = [t for t in raw_answers if normalize_answer(t)]
            if ref.get("is_impossible", False) or not golds:
                golds = [""]
        else:
            raw_ans = str(ref.get("answer") or "")
            golds = [raw_ans] if normalize_answer(raw_ans) else [""]

        pred = out.get("answer", "")
        f1 = f1_score(pred, golds)
        scored_examples.append(
            {
                "qid": qid,
                "question": out.get("question"),
                "pred": pred,
                "gold": golds,
                "abstained": out.get("abstained"),
                "cited_pids": out.get("cited_pids"),
                "f1": f1,
            }
        )

    # Sắp xếp theo F1
    scored_examples.sort(key=lambda x: x["f1"], reverse=True)
    best_5 = scored_examples[:5]
    worst_5 = scored_examples[-5:]

    print("\n--- 5 VÍ DỤ TỐT NHẤT ---")
    for ex in best_5:
        print(f"[{ex['qid']}] F1: {ex['f1'] * 100:.1f}% | Q: {ex['question']}")
        print(f"  Pred: {ex['pred']} (Nguồn: {ex['cited_pids']}) | Gold: {ex['gold']}")

    print("\n--- 5 VÍ DỤ LỖI TIÊU BIỂU ---")
    for ex in worst_5:
        print(f"[{ex['qid']}] F1: {ex['f1'] * 100:.1f}% | Q: {ex['question']}")
        print(f"  Pred: '{ex['pred']}' (Từ chối: {ex['abstained']}) | Gold: {ex['gold']}")

    # 7. Xuất file kết quả theo schema docs/03 §3.10
    results_dir_str = cfg.get("results_dir", "results/rag")
    results_dir = Path(results_dir_str)
    if not results_dir.is_absolute():
        results_dir = _ROOT_DIR / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    result_payload = {
        "exp_id": exp_id,
        "module": "rag",
        "description": cfg.get("description", ""),
        "owner": cfg.get("owner", "tv3"),  # mặc định tv3 như trước; config có thể ghi đè
        "date": datetime.date.today().isoformat(),
        "config_path": str(
            config_path.relative_to(_ROOT_DIR)
            if config_path.is_relative_to(_ROOT_DIR)
            else config_path
        ),
        "split": split_name,
        "n_examples": len(outputs),
        "metrics": metrics,
        "artifacts": {
            "predictions": str(
                pred_file.relative_to(_ROOT_DIR)
                if pred_file.is_relative_to(_ROOT_DIR)
                else pred_file
            )
        },
    }

    result_out_file = results_dir / f"{exp_id}.json"
    write_json(result_payload, result_out_file)
    print(f"\n[eval_rag] Đã ghi kết quả chính thức vào: {result_out_file}")


if __name__ == "__main__":
    main()
