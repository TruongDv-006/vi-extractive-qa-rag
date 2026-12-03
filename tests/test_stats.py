"""Bootstrap phải giữ cặp và đơn vị, tái lập được, không chấp nhận dữ liệu hỏng."""

import numpy as np
import pytest

from viqa.evaluation.stats import bootstrap_ci, paired_bootstrap


def test_constant_and_scale_preserved():
    assert bootstrap_ci([72.0] * 5) == (72, 72)
    assert bootstrap_ci([0.2, 0.4, 0.8], seed=9) == bootstrap_ci([0.2, 0.4, 0.8], seed=9)
    low, high = bootstrap_ci([20, 40, 80], n=5000)
    assert 20 <= low <= np.mean([20, 40, 80]) <= high <= 80


def test_paired_null_and_constant_improvement():
    assert paired_bootstrap([1, 2, 3], [1, 2, 3]) == 1
    assert paired_bootstrap([2, 3, 4], [1, 2, 3], n=999) == 0.001
    assert paired_bootstrap([2, 3, 4], [1, 2, 3]) == paired_bootstrap([1, 2, 3], [2, 3, 4])


@pytest.mark.parametrize("scores", [[], [float("nan")], [float("inf")], [[1, 2]]])
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        bootstrap_ci(scores)


def test_invalid_protocol():
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])
    with pytest.raises(ValueError):
        bootstrap_ci([1], n=0)
    with pytest.raises(ValueError):
        bootstrap_ci([1], confidence=1)
