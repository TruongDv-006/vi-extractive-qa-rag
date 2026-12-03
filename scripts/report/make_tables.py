"""Tái tạo bảng mọi module từ results/; không cần GPU hoặc dữ liệu gốc."""

from __future__ import annotations

import argparse
from pathlib import Path

from viqa.reporting.artifacts import make_tables


def main() -> None:
    """CLI tạo CSV, LaTeX và manifest nguồn cho báo cáo."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=root / "results")
    parser.add_argument("--output-dir", type=Path, default=root / "results/tables")
    parser.add_argument("--shared-dir", type=Path, default=root / "reports/shared/tables")
    args = parser.parse_args()
    report = make_tables(args.results_root, args.output_dir, args.shared_dir)
    print("Tables:", report["table_rows"], "partial:", report["partial_results"])


if __name__ == "__main__":
    main()
