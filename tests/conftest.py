"""Cấu hình chung cho pytest.

Tạm thời thêm `src/` vào sys.path để import được `viqa` khi chưa có pyproject.toml
(T1-TV2-01). Khi đã `pip install -e .` thì đoạn này vô hại; có thể xóa sau.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
