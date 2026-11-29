"""Chạy thử Extractive QA trên một cặp (câu hỏi, đoạn văn) và in n-best.

Task: T2-TV1-04 (TV1). Logic nằm trong `viqa.qa.predictor.QAPredictor`.

Cách chạy (checkpoint local hoặc HF Hub id private, cần HF_TOKEN; CPU chạy được, chỉ chậm hơn):
    python scripts/qa/predict_qa.py --checkpoint truongdinh/viqa-xlmr-base-E1.1 \
        --results results/qa/E1.1.json \
        --question "Thủ đô của Việt Nam là gì?" --context "Hà Nội là thủ đô của Việt Nam."
`--results` lấy τ đã tune trên val từ file kết quả (cho checkpoint chưa có null_threshold.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Giữ để script chạy được trên Kaggle/Colab mà không cần `pip install -e .` (như các script khác).
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.qa.predictor import QAPredictor, load_null_threshold_from_results  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="thư mục checkpoint hoặc HF Hub id")
    parser.add_argument("--question", required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--null-threshold", type=float, default=None, help="τ (ghi đè)")
    parser.add_argument("--results", type=Path, default=None,
                        help="results/qa/<exp_id>.json để lấy τ đã tune trên val")
    parser.add_argument("--top", type=int, default=5, help="số ứng viên n-best in ra")
    args = parser.parse_args()

    tau = args.null_threshold
    if tau is None and args.results is not None:
        tau = load_null_threshold_from_results(args.results)
    qa = QAPredictor.from_pretrained(args.checkpoint, null_threshold=tau)
    ans = qa.predict(args.question, args.context)
    print(f"Model: {qa.model_type} | τ = {qa.null_threshold}")
    print(f"Trả lời: {ans['text']!r}" if not ans["is_null"] else "Trả lời: (không có đáp án)")
    print(f"null_odds = {ans['null_odds']} ({'>' if ans['is_null'] else '≤'} τ)")
    print("n-best:")
    for cand in ans["candidates"][: args.top]:
        print("  " + json.dumps(cand, ensure_ascii=False))


if __name__ == "__main__":
    main()
