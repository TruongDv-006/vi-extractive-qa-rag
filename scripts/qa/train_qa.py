"""Huấn luyện Extractive QA (XLM-R) và đánh giá trên val.

Task: T1-TV1-07 (TV1). Logic nằm trong `viqa.qa.train`; script chỉ đọc config và gọi `run`.

Cách chạy (smoke E1.0, cần GPU, chạy trên Kaggle/Colab qua notebooks/colab/run_qa.ipynb):
    python scripts/qa/train_qa.py --config configs/qa/xlmr_base.yaml \
        --set exp_id=E1.0 --set data.train_fraction=0.2 --set train.num_epochs=1

Bản tối thiểu: đọc YAML và `--set khóa.con=giá_trị` bằng helper tạm dưới đây.
TODO(TV1): đổi sang `viqa.common.config.load_config` + `add_common_args` khi TV2 merge
(T1-TV2-03), khi đó config sẽ kế thừa `configs/base.yaml`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
# TODO(TV1): bỏ dòng này khi đã có pyproject.toml và `pip install -e .` (T1-TV2-01).
sys.path.insert(0, str(REPO_ROOT / "src"))

from viqa.qa.train import run  # noqa: E402


def apply_override(cfg: dict[str, Any], override: str) -> None:
    """Áp một ghi đè dạng `a.b.c=giá_trị`; giá trị được ép kiểu bằng YAML (số, bool, null)."""
    key, sep, raw = override.partition("=")
    if not sep:
        raise ValueError(f"--set cần dạng khóa=giá_trị, nhận được: {override!r}")
    node = cfg
    *parents, last = key.strip().split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = yaml.safe_load(raw)


def load_config(path: Path, overrides: list[str]) -> dict[str, Any]:
    """Đọc YAML, áp các `--set`, rồi thay `${exp_id}` trong `output_dir`."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for ov in overrides:
        apply_override(cfg, ov)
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
