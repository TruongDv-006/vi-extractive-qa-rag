from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ["WANDB_MODE"] = "disabled"


@pytest.fixture
def tiny_corpus() -> list[dict[str, str]]:
    return [
        {"pid": "p1", "doc_id": "d1", "title": "A", "text": "hà nội là thủ đô", "source": "sample"},
        {
            "pid": "p2",
            "doc_id": "d2",
            "title": "B",
            "text": "đà nẵng là thành phố biển",
            "source": "sample",
        },
        {
            "pid": "p3",
            "doc_id": "d3",
            "title": "C",
            "text": "sông hồng chảy qua miền bắc",
            "source": "sample",
        },
    ]


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"
