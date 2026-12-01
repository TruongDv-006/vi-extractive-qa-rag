"""Gộp các file kết quả của một sweep thành `results/qa/<sweep_id>.json`.

Task: T2-TV1-06 (TV1). Logic nằm trong `viqa.qa.sweep.merge_sweep`.

Cách chạy (sau khi đã chạy train_qa.py cho từng giá trị, KHÔNG chạy eval_qa.py):
    python scripts/qa/merge_sweep.py --sweep-id E1.7 --param train.learning_rate \
        results/qa/E1.7-lr2e-5.json results/qa/E1.7-lr3e-5.json results/qa/E1.7-lr5e-5.json
Sweep dạng lưới (E1.5): lặp lại --param cho mỗi khóa. Không dùng nargs="+" vì khi đó argparse
nuốt luôn các đường dẫn file đứng sau vào --param (lỗi gặp trên Kaggle ngày 01/12/2026):
    python scripts/qa/merge_sweep.py --sweep-id E1.5 \
        --param preprocess.max_length --param preprocess.doc_stride results/qa/E1.5-*.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Giữ để script chạy được trên Kaggle/Colab mà không cần `pip install -e .` (như các script khác).
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.qa.sweep import merge_sweep  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path, help="file kết quả của từng lần chạy")
    parser.add_argument("--sweep-id", required=True, help="exp_id của sweep, vd. E1.7")
    parser.add_argument("--param", required=True, action="append",
                        help="khóa tham số, vd. train.learning_rate; lặp lại cho sweep lưới")
    parser.add_argument("--out", type=Path, default=None,
                        help="file đầu ra (mặc định results/qa/<sweep_id>.json)")
    args = parser.parse_args()

    results = [json.loads(p.read_text(encoding="utf-8")) for p in args.files]
    merged = merge_sweep(results, args.sweep_id, args.param)
    out = args.out or REPO_ROOT / "results" / "qa" / f"{args.sweep_id}.json"
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in merged["runs"]:
        mark = "  ← tốt nhất" if row["exp_id"] == merged["best"]["exp_id"] else ""
        values = ", ".join(f"{p}={row[p]}" for p in args.param)
        print(f"{values}: F1 val = {row['f1']} "
              f"(EM {row['exact']}, HasAns F1 {row['HasAns_f1']}, "
              f"NoAns {row['NoAns_exact']}){mark}")
    print("Đã ghi", out)


if __name__ == "__main__":
    main()
