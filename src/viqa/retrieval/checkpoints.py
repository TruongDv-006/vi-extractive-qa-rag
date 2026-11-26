"""Checkpoint JSONL theo thứ tự câu hỏi, phục hồi dòng cuối ghi dở."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_digest(path: Path) -> str:
    """Hash file theo khối, tránh đọc toàn bộ index vào RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resume_count(path: Path, questions: list[dict[str, Any]]) -> int:
    """Đếm prefix hợp lệ và loại duy nhất dòng cuối ghi dở khi tiến trình bị ngắt."""
    if not path.exists():
        return 0
    count = 0
    with path.open("r+b") as handle:
        while True:
            position = handle.tell()
            line = handle.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if handle.read(1):
                    raise ValueError("Checkpoint JSONL hỏng ở giữa file") from None
                handle.truncate(position)
                break
            if count >= len(questions) or row.get("qid") != questions[count]["qid"]:
                raise ValueError("Checkpoint không khớp thứ tự qrels")
            # Một dòng JSON đầy đủ nhưng thiếu newline vẫn phải được ngăn với dòng kế.
            if not line.endswith(b"\n"):
                handle.write(b"\n")
            count += 1
    return count
