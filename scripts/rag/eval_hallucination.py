"""Đánh giá ảo giác (E4.1 & E4.2): gộp nhãn tay, tính κ, xuất kết quả JSON.

Task: T3-TV3-02 (TV3). Theo docs/04 §2.4, §8 và docs/03 §3.10.
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.io import write_json, write_jsonl  # noqa: E402
from viqa.evaluation.hallucination import (  # noqa: E402
    agreement,
    auto_judge,
    compute_hallucination_metrics,
    evaluate_auto_judge,
    merge,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá gán nhãn ảo giác và độ đồng thuận.")
    parser.add_argument(
        "--annotations",
        nargs="+",
        required=True,
        help="Danh sách file CSV đã gán nhãn (vd. results/hallucination/annotations/batch1_tv*.csv).",  # noqa: E501 (giu nguyen chuoi prompt/log)
    )
    parser.add_argument(
        "--key",
        nargs="+",
        required=True,
        help="File khóa tương ứng (vd. results/hallucination/annotations/key_batch1.csv).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/hallucination",
        help="Thư mục xuất E4.1.json / E4.2.json.",
    )
    parser.add_argument(
        "--auto-method",
        choices=["none", "nli", "llm"],
        default="none",
        help="Chạy thêm bộ chấm tự động (E4.2) nếu chọn 'nli' hoặc 'llm'.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Ngưỡng entailment cho NLI.")
    parser.add_argument("--nli-model", type=str, default=None, help="Model NLI tùy chọn.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    merged = merge(args.annotations, args.key)
    agree = agreement(merged)
    metrics = compute_hallucination_metrics(merged)

    disagreements = [r["sample_id"] for r in merged if not r["has_majority"]]

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = _ROOT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(merged, out_dir / "merged_annotations.jsonl")

    e41_payload = {
        "exp_id": "E4.1",
        "module": "hallucination",
        "description": "Đánh giá ảo giác gán nhãn tay 6 nhãn và độ đồng thuận Fleiss'/Cohen's kappa",  # noqa: E501 (giu nguyen chuoi prompt/log)
        "owner": "tv3",
        "date": datetime.date.today().isoformat(),
        "n_examples": metrics["overall"]["n_total"],
        "agreement": agree,
        "disagreed_sample_ids": disagreements,
        "metrics": metrics,
        "artifacts": {
            "merged_annotations": "results/hallucination/merged_annotations.jsonl",
        },
    }
    write_json(e41_payload, out_dir / "E4.1.json")

    print("=" * 60)
    print(f"KẾT QUẢ E4.1 — ĐỘ ĐỒNG THUẬN & ẢO GIÁC ({metrics['overall']['n_total']} mẫu)")
    print("=" * 60)
    print(f"Số mẫu chung: {agree['n_shared']} | Fleiss' kappa: {agree['fleiss_kappa']}")
    print(f"Cohen's kappa từng cặp: {agree['cohen_pairwise']}")
    print(f"Số mẫu cần thảo luận (3 người khác nhau): {len(disagreements)}")
    for cond, m in metrics["by_condition"].items():
        print(
            f"  [{cond}] n={m['n_total']} | Hallucination={m['hallucination_rate']}% "
            f"| Unsupported={m['unsupported_rate']}% | RefusalAcc={m['refusal_accuracy']}%"
        )

    if args.auto_method != "none":
        auto_records = auto_judge(
            merged,
            method=args.auto_method,
            threshold=args.threshold,
            model_id=args.nli_model,
        )
        auto_eval = evaluate_auto_judge(auto_records, merged)
        e42_payload = {
            "exp_id": "E4.2",
            "module": "hallucination",
            "description": f"Bộ chấm ảo giác tự động ({args.auto_method}) đối chiếu với nhãn tay",
            "owner": "tv3",
            "date": datetime.date.today().isoformat(),
            "method": args.auto_method,
            "threshold": args.threshold,
            "n_examples": auto_eval["n_compared"],
            "metrics": auto_eval,
        }
        write_json(e42_payload, out_dir / "E4.2.json")
        print(
            f"\n[E4.2 - {args.auto_method}] Accuracy={auto_eval['accuracy']}% | "
            f"Cohen's kappa={auto_eval['cohen_kappa']}"
        )


if __name__ == "__main__":
    main()
