"""Gộp 4 lần đánh giá base/LoRA thành `results/lora/E5.1.json` (T3-TV1-02, chạy CPU).

Logic nằm trong `viqa.lora.compare.compare_base_lora`.

Cách chạy (sau khi đã có E5.1-{base,lora}-{hybrid,oracle}.json và E5.1_train.json):
    python scripts/lora/compare_base_lora.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Giữ để script chạy được trên Kaggle/Colab mà không cần `pip install -e .` (như các script khác).
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.common.io import read_json, write_json  # noqa: E402
from viqa.lora.compare import MODES, compare_base_lora  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exp", default="E5.1", help="tiền tố exp_id (mặc định E5.1)")
    parser.add_argument("--dir", type=Path, default=REPO_ROOT / "results" / "lora")
    args = parser.parse_args()

    runs = {f"{m}-{mode}": read_json(args.dir / f"{args.exp}-{m}-{mode}.json")
            for m in ("base", "lora") for mode in MODES}
    result = compare_base_lora(runs, read_json(args.dir / f"{args.exp}_train.json"))
    out = args.dir / f"{args.exp}.json"
    write_json(result, out)
    for mode, delta in result["delta_lora_minus_base"].items():
        print(f"{mode}: " + ", ".join(f"{k} {v:+}" for k, v in delta.items()))
    print("Đã ghi", out)


if __name__ == "__main__":
    main()
