"""Huấn luyện Extractive QA (XLM-R) và đánh giá trên val.

Task: T1-TV1-07 (TV1). Logic nằm trong `viqa.qa.train`; script chỉ đọc config và gọi `run`.

Cách chạy (smoke E1.0, cần GPU, chạy trên Kaggle/Colab qua notebooks/colab/run_qa.ipynb):
    python scripts/qa/train_qa.py --config configs/qa/xlmr_base.yaml \
        --set exp_id=E1.0 --set data.train_fraction=0.2 --set train.num_epochs=1

Đọc YAML và `--set khóa.con=giá_trị` bằng `viqa.common.config.load_config` (TV2), sau đó thay
`${exp_id}` trong `output_dir`. Config QA chưa kế thừa `configs/base.yaml` để các thí nghiệm
E1.x đã chạy giữ nguyên config đã resolve.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
# Giữ để script chạy được trên Kaggle/Colab mà không cần `pip install -e .` (như các script khác).
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.common.config import load_config as load_yaml_config  # noqa: E402
from viqa.qa.train import run  # noqa: E402


def load_config(path: Path, overrides: list[str]) -> dict[str, Any]:
    """Đọc YAML, áp các `--set` (ép kiểu bằng YAML), rồi thay `${exp_id}` trong `output_dir`."""
    cfg = load_yaml_config(path, overrides)
    cfg["output_dir"] = str(cfg["output_dir"]).replace("${exp_id}", str(cfg["exp_id"]))
    cfg["_config_path"] = path.as_posix()
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="file YAML trong configs/")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="ghi đè khóa.con=giá_trị (lặp được)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print("Config đã resolve:")
    print(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")},
                     ensure_ascii=False, indent=2))
    result = run(cfg)
    print("Kết quả (val):", json.dumps(result["metrics"], ensure_ascii=False))
    print(f"Đã ghi results/qa/{cfg['exp_id']}.json và {cfg['output_dir']}/")


if __name__ == "__main__":
    main()
