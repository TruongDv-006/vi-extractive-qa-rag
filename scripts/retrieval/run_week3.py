"""CLI mỏng cho ablation, đường cong và phân tích lỗi retrieval tuần 3."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from viqa.retrieval.week3 import main  # noqa: E402

if __name__ == "__main__":
    main()
