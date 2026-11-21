"""Đánh giá checkpoint Extractive QA trên test, với ngưỡng null τ tune trên val.

Task: T2-TV1-02 (TV1). Logic nằm trong `viqa.qa.train.run_eval`; script chỉ đọc config và gọi.

Cách chạy (sau train_qa.py, cùng config; nên chạy trên GPU qua notebooks/colab/run_qa.ipynb):
    python scripts/qa/eval_qa.py --config configs/qa/xlmr_base.yaml --split test
    # checkpoint ở nơi khác (thư mục local hoặc HF Hub id private, cần HF_TOKEN):
    python scripts/qa/eval_qa.py --config configs/qa/xlmr_base.yaml \
        --checkpoint <user>/viqa-xlmr-base-E1.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# train_qa.py nằm cùng thư mục (Python tự thêm thư mục của script vào sys.path); import nó cũng
# thêm src/ vào sys.path. TODO(TV1): đổi sang viqa.common.config khi TV2 merge (T1-TV2-03).
from train_qa import load_config

from viqa.qa.train import run_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="file YAML trong configs/")
    parser.add_argument("--split", default="test", help="split cần đánh giá (mặc định test)")
    parser.add_argument(
        "--checkpoint", default=None,
        help="thư mục checkpoint hoặc HF Hub id; mặc định <output_dir>/checkpoint-best",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="ghi đè khóa.con=giá_trị (lặp được)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    result = run_eval(cfg, split=args.split, checkpoint=args.checkpoint)
    print(f"Kết quả ({args.split}, τ={result['null_threshold']}):",
          json.dumps(result["metrics"], ensure_ascii=False))
    print(f"Đã ghi results/qa/{cfg['exp_id']}.json và {cfg['output_dir']}/")


if __name__ == "__main__":
    main()
