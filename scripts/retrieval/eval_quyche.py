"""Đánh giá retrieval quy chế theo Điều hoặc so sánh cách chia chunk."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from viqa.retrieval.quyche_experiments import main  # noqa: E402

if __name__ == "__main__":
    main()
