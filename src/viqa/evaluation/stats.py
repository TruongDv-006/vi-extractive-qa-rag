"""Bootstrap theo cặp ví dụ; điểm đầu vào giữ nguyên đơn vị (0..1 hoặc 0..100)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _scores(values: Sequence[float]) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError("Điểm phải là vector một chiều, không rỗng, hữu hạn")
    return result


def _means(values: np.ndarray, n: int, seed: int) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("Số lần bootstrap phải là số nguyên dương")
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    # Không tạo ma trận n x số ví dụ: giữ bộ nhớ tối đa khoảng 8 MB mỗi lô.
    batch = max(1, min(n, 1_000_000 // len(values)))
    for start in range(0, n, batch):
        size = min(batch, n - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        means[start : start + size] = values[indices].mean(axis=1)
    return means


def bootstrap_ci(
    scores: Sequence[float],
    n: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Khoảng percentile cho trung bình; chỉ áp dụng metric trung bình theo ví dụ."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence phải nằm trong (0, 1)")
    means = _means(_scores(scores), n, seed)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n: int = 1000,
    seed: int = 42,
) -> float:
    """p-value hai phía của chênh lệch trung bình, bootstrap dưới H0 được tâm hóa.

    a[i] và b[i] phải cùng qid và thứ tự do caller kiểm tra. Không dùng cho F1
    gộp từ confusion matrix; cần callback tính lại metric đó trong từng lần lấy mẫu.
    Dùng hiệu chỉnh +1 để p-value Monte Carlo không bằng 0.
    """
    left, right = _scores(a), _scores(b)
    if left.shape != right.shape:
        raise ValueError("Hai hệ thống phải có cùng số ví dụ đã căn qid")
    delta = left - right
    observed = abs(float(delta.mean()))
    null = _means(delta - delta.mean(), n, seed)
    return float((1 + np.count_nonzero(np.abs(null) >= observed)) / (n + 1))
