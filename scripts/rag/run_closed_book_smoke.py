"""Chạy thí nghiệm Closed-book baseline trên 200 câu val (Task T1-TV3-04, E3.1 smoke).

Đầu vào:
    - Tập câu hỏi val: data/processed/viquad/val.jsonl (hoặc mẫu data/samples/viquad_sample.jsonl)
    - Cấu hình: configs/rag/closed_book.yaml

Đầu ra:
    - results/rag/E3.1.json (kết quả metric tổng hợp)
    - outputs/rag/E3.1/predictions_val200.jsonl (chi tiết từng câu trả lời)

Cách chạy:
    python scripts/rag/run_closed_book_smoke.py --config configs/rag/closed_book.yaml
    # Chạy thử trên CPU với dữ liệu mẫu (dry-run):
    python scripts/rag/run_closed_book_smoke.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.common.io import read_jsonl, write_jsonl  # noqa: E402
from viqa.evaluation.qa_metrics import (  # noqa: E402
    exact_match,
    f1_score,
    normalize_answer,
)
from viqa.generation.llm import LLMGenerator  # noqa: E402
from viqa.generation.prompts import (  # noqa: E402
    CLOSED_BOOK_UNKNOWN,
    build_prompt,
)


def sample_val_questions(
    records: list[dict[str, Any]],
    n_samples: int = 200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Lấy mẫu phân tầng (stratified) n câu hỏi theo tỉ lệ có/không đáp án.

    Args:
        records: Danh sách các câu hỏi từ tập val.
        n_samples: Số lượng câu hỏi cần lấy.
        seed: Seed ngẫu nhiên để tái lập.

    Returns:
        Danh sách n câu hỏi ngẫu nhiên giữ đúng tỉ lệ is_impossible.
    """
    if len(records) <= n_samples:
        return records

    rng = random.Random(seed)
    has_ans = [r for r in records if not r.get("is_impossible", False)]
    no_ans = [r for r in records if r.get("is_impossible", False)]

    ratio_no_ans = len(no_ans) / len(records)
    n_no_ans = int(round(n_samples * ratio_no_ans))
    n_has_ans = n_samples - n_no_ans

    sampled_has = rng.sample(has_ans, min(n_has_ans, len(has_ans)))
    sampled_no = rng.sample(no_ans, min(n_no_ans, len(no_ans)))

    sampled = sampled_has + sampled_no
    rng.shuffle(sampled)
    return sampled


def check_is_refusal(text: str) -> bool:
    """Kiểm tra câu trả lời có phải là câu từ chối hay không."""
    normalized = normalize_answer(text).lower()
    refusal_keywords = [
        "toi khong biet",
        "khong biet",
        "khong tim thay",
        "khong ro",
        "khong the xac dinh",
        "chua ro",
        "khong co thong tin",
    ]
    return any(kw in normalized for kw in refusal_keywords)


def evaluate_closed_book(
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tính toán toàn diện các metric cho Closed-book (EM, F1, Contain, Refusal)."""
    total = len(predictions)
    if total == 0:
        return {}

    em_list: list[float] = []
    f1_list: list[float] = []
    contain_list: list[float] = []
    refusal_count = 0

    has_ans_em: list[float] = []
    has_ans_f1: list[float] = []
    no_ans_em: list[float] = []

    for item in predictions:
        pred_text = item["prediction"]
        golds = item["gold_answers"]
        is_impossible = item["is_impossible"]

        em = exact_match(pred_text, golds)
        f1 = f1_score(pred_text, golds)
        em_list.append(em)
        f1_list.append(f1)

        is_refusal = check_is_refusal(pred_text)
        if is_refusal:
            refusal_count += 1

        if is_impossible:
            no_ans_em.append(em)
        else:
            has_ans_em.append(em)
            has_ans_f1.append(f1)

            # Tính Contain: xem ít nhất 1 gold answer có nằm trong câu trả lời không
            norm_pred = normalize_answer(pred_text)
            has_contain = any(
                normalize_answer(g) in norm_pred for g in golds if normalize_answer(g)
            )
            contain_list.append(1.0 if has_contain else 0.0)

    return {
        "exact": round(sum(em_list) / total * 100, 2),
        "f1": round(sum(f1_list) / total * 100, 2),
        "has_ans_exact": round(sum(has_ans_em) / len(has_ans_em) * 100, 2) if has_ans_em else 0.0,
        "has_ans_f1": round(sum(has_ans_f1) / len(has_ans_f1) * 100, 2) if has_ans_f1 else 0.0,
        "no_ans_exact": round(sum(no_ans_em) / len(no_ans_em) * 100, 2) if no_ans_em else 0.0,
        "contain": round(sum(contain_list) / len(contain_list) * 100, 2) if contain_list else 0.0,
        "refusal_rate": round(refusal_count / total * 100, 2),
        "n_total": total,
        "n_has_ans": len(has_ans_em),
        "n_no_ans": len(no_ans_em),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/rag/closed_book.yaml")
    parser.add_argument("--sample-size", type=int, default=200, help="Số câu val cần chạy smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--quantization", type=str, default="4bit")
    parser.add_argument("--dry-run", action="store_true", help="Chạy thử với dữ liệu mẫu trên CPU")
    args = parser.parse_args()

    # Xác định đường dẫn dữ liệu
    val_path = REPO_ROOT / "data/processed/viquad/val.jsonl"
    sample_path = REPO_ROOT / "data/samples/viquad_sample.jsonl"

    if args.dry_run or not val_path.exists():
        print(f"[THÔNG BÁO] Không tìm thấy '{val_path}', dùng dữ liệu mẫu: '{sample_path}'")
        data_source = sample_path
        n_samples = min(args.sample_size, 50)
    else:
        data_source = val_path
        n_samples = args.sample_size

    print(f"-> Đang nạp câu hỏi từ: {data_source}")
    records = read_jsonl(data_source)
    subset = sample_val_questions(records, n_samples=n_samples, seed=args.seed)
    print(f"-> Đã chọn {len(subset)} câu hỏi (Seed: {args.seed})")

    # Khởi tạo mô hình
    if args.dry_run:
        print("[Dry-run] Giả lập câu trả lời (Mock generator) để kiểm tra pipeline...")
        predictions = []
        for r in subset:
            is_imp = r.get("is_impossible", False)
            golds = (r.get("answers") or {}).get("text", [])
            pred_text = (
                CLOSED_BOOK_UNKNOWN if is_imp else (golds[0] if golds else "Tôi không biết.")
            )
            predictions.append(
                {
                    "qid": r["qid"],
                    "question": r["question"],
                    "is_impossible": is_imp,
                    "gold_answers": golds if not is_imp else [""],
                    "prediction": pred_text,
                    "latency_ms": 10.0,
                }
            )
    else:
        generator = LLMGenerator(
            model_id=args.model_id,
            quantization=args.quantization,
            gen_cfg={"max_new_tokens": 128, "do_sample": False},
        )
        generator.warmup()

        predictions = []
        start_time = time.time()

        for i in range(0, len(subset), args.batch_size):
            batch = subset[i : i + args.batch_size]
            batch_messages = [
                build_prompt(r["question"], mode="closed_book", version="v0") for r in batch
            ]
            outputs = generator.generate(batch_messages)

            for r, out in zip(batch, outputs, strict=False):
                is_imp = r.get("is_impossible", False)
                golds = (r.get("answers") or {}).get("text", [])
                predictions.append(
                    {
                        "qid": r["qid"],
                        "question": r["question"],
                        "is_impossible": is_imp,
                        "gold_answers": golds if not is_imp else [""],
                        "prediction": out["text"],
                        "latency_ms": out["ms"],
                    }
                )

            print(f"Đã xử lý {min(i + args.batch_size, len(subset))}/{len(subset)} câu...")

        (time.time() - start_time) / 60.0

    # Đánh giá kết quả
    metrics = evaluate_closed_book(predictions)

    print("\n" + "=" * 50)
    print("KẾT QUẢ CLOSED-BOOK BASELINE (E3.1 SMOKE)")
    print("=" * 50)
    print(
        f"- Số câu đánh giá: {metrics['n_total']} (Có đáp án: {metrics['n_has_ans']}, Không: {metrics['n_no_ans']})"  # noqa: E501 (giu nguyen chuoi prompt/log)
    )
    print(f"- Exact Match (EM): {metrics['exact']}%")
    print(f"- F1-Score:         {metrics['f1']}%")
    print(f"- HasAns F1:        {metrics['has_ans_f1']}%")
    print(f"- NoAns Exact:      {metrics['no_ans_exact']}%")
    print(f"- Contain:          {metrics['contain']}%")
    print(f"- Tỉ lệ từ chối:    {metrics['refusal_rate']}%")

    # Lưu file chi tiết câu trả lời
    out_dir = REPO_ROOT / "outputs/rag/E3.1"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions_val200.jsonl"
    write_jsonl(predictions, pred_path)
    print(f"\n[OK] Đã lưu dự đoán chi tiết: {pred_path}")

    # Lưu file kết quả theo schema docs/03 §3.10
    result_data = {
        "exp_id": "E3.1",
        "module": "rag",
        "description": f"Closed-book baseline với LLM ({args.model_id} {args.quantization})",
        "owner": "tv3",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "config_path": "configs/rag/closed_book.yaml",
        "hardware": "Kaggle T4 x1" if not args.dry_run else "CPU (Dry-run)",
        "split": "val_smoke_200",
        "n_examples": metrics["n_total"],
        "metrics": metrics,
        "artifacts": {
            "predictions": str(pred_path.relative_to(REPO_ROOT)),
        },
    }

    res_dir = REPO_ROOT / "results/rag"
    res_dir.mkdir(parents=True, exist_ok=True)
    res_file = res_dir / "E3.1.json"
    with res_file.open("w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    print(f"[OK] Đã lưu file kết quả: {res_file}")

    print("\n--- 5 Ví dụ tiêu biểu cho Proposal ---")
    for s in predictions[:5]:
        print(f"Q: {s['question']}")
        print(f"  Gold: {s['gold_answers']}")
        print(f"  Pred: {s['prediction']}\n")


if __name__ == "__main__":
    main()
