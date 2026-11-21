"""Đường dẫn không phụ thuộc thư mục làm việc hiện tại."""

from __future__ import annotations

from pathlib import Path


def _find_project_root() -> Path:
    current = Path(__file__).resolve()
    for parent in (current, *current.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Không tìm thấy pyproject.toml của dự án")


PROJECT_ROOT = _find_project_root()


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
