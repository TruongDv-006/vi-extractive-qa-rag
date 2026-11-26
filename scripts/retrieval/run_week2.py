"""Chạy ma trận retrieval tuần 2 trên GPU Kaggle/Colab."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from viqa.retrieval.week2 import main  # noqa: E402

if __name__ == "__main__":
    main()
