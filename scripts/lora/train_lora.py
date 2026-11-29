"""Huấn luyện QLoRA (E5.1) trên dữ liệu SFT `data/processed/sft/{train,val}.jsonl`.

Task: T3-TV1-01 (TV1). Logic nằm trong `viqa.lora.train`; script chỉ đọc config và gọi `run`.

Cách chạy (cần GPU, chạy trên Kaggle/Colab qua notebooks/colab/run_lora.ipynb):
    python scripts/lora/build_sft_data.py --config configs/lora/sft_data.yaml
    python scripts/lora/train_lora.py --config configs/lora/qwen2.5-1.5b_qlora.yaml
    # chạy thử nhanh: --set train.max_steps=10 (xem notebook)
Kiểm tra độ dài mẫu trên CPU (không cần GPU, chỉ tải tokenizer):
    python scripts/lora/train_lora.py --config configs/lora/qwen2.5-1.5b_qlora.yaml --check-lengths
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # để chạy được cả khi chưa `pip install -e .`
    sys.path.insert(0, str(_ROOT / "src"))

from viqa.common.config import add_common_args, load_config  # noqa: E402
from viqa.common.io import read_jsonl  # noqa: E402
from viqa.common.paths import resolve  # noqa: E402
from viqa.lora.train import run, tokenize_sft_split  # noqa: E402


def check_lengths(cfg: dict) -> None:
    """Mã hóa dữ liệu SFT bằng tokenizer thật và in số mẫu bị bỏ vì quá `max_seq_len`."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    for split in ("train_file", "val_file"):
        _, stats = tokenize_sft_split(
            read_jsonl(resolve(cfg["data"][split])), tokenizer, int(cfg["train"]["max_seq_len"])
        )
        print(f"[{split}] {json.dumps(stats, ensure_ascii=False)}")


def main() -> None:
    # Console Windows mặc định cp1252, in tiếng Việt sẽ lỗi UnicodeEncodeError.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument(
        "--check-lengths", action="store_true", help="chỉ đo độ dài token (CPU) rồi thoát"
    )
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.dry_run:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return
    if args.check_lengths:
        check_lengths(cfg)
        return
    result = run(cfg)
    print(
        f"Xong {result['exp_id']}: train_loss={result['train_loss']}, "
        f"best_eval_loss={result['best_eval_loss']}, {result['runtime_minutes']} phút, "
        f"adapter: {result['adapter_dir']}"
    )


if __name__ == "__main__":
    main()
