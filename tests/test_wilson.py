"""Intervalo de Wilson usado en la validación externa."""

import pytest

from src.evaluation import wilson_interval


@pytest.mark.parametrize("k, n, low, high", [
    (22, 22, 0.8513, 1.0),      # todos aciertos: el límite inferior no es 1
    (3, 4, 0.3006, 0.9544),
    (32, 33, 0.8468, 0.9946),
    (0, 10, 0.0, 0.2775),
])
def test_wilson_known_values(k, n, low, high):
    lo, hi = wilson_interval(k, n)
    assert lo == pytest.approx(low, abs=1e-4) and hi == pytest.approx(high, abs=1e-4)


def test_wilson_empty():
    assert wilson_interval(0, 0) is None
