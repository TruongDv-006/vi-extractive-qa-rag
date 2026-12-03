"""Tái tạo hình từ metric/CSV đã lưu; không chạy lại mô hình."""

from __future__ import annotations

import argparse
from pathlib import Path

from viqa.reporting.artifacts import make_figures


def main() -> None:
    """CLI sinh PNG/PDF và bản sao cho báo cáo ACL."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=root / "results")
    parser.add_argument("--output-dir", type=Path, default=root / "results/figures")
    parser.add_argument("--shared-dir", type=Path, default=root / "reports/shared/figures")
    args = parser.parse_args()
    report = make_figures(args.results_root, args.output_dir, args.shared_dir)
    print("Figures:", ", ".join(report["generated"]))


if __name__ == "__main__":
    main()
